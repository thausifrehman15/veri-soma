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
            # Close-range (<1.5m) fresh VLM 'open' overrides a far (3.0m) 'closed' verdict
            d2 = reloaded.upsert_landmark("door", (4.05, 0.02), (3.0, 0.0), state="open")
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
            # Symmetric open->closed requires 2 distinct poses (or higher conf / handle_rule)
            d_closed_1 = store.upsert_landmark("door", (4.2, 1.1), (1.0, 1.0), state="closed", confidence=0.88)
            self.assertEqual(d_closed_1["state"], "open")
            self.assertTrue(d_closed_1.get("state_flip_pending", False))
            d_closed = store.upsert_landmark("door", (4.2, 1.1), (0.5, 1.0), state="closed", confidence=0.88)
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

    def test_ordinal_spatial_nl_goals_and_visual_slam_alignment(self):
        import cv2
        import time
        from scripts.align_slam_map import align_slam_map_artifacts
        from vlm.semantic_map import SemanticMapStore
        from vlm.visual_align import (
            VisualLoopClosureMonitor,
            compute_manhattan_snap_angle,
            extract_bbox_visual_descriptor,
            solve_se2_alignment,
        )

        # 1. Ordinal + side + state queries: "go to the third door on the right"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sem_yaml = tmp_dir / "semantic_map.yaml"
            store = SemanticMapStore(semantic_yaml_path=sem_yaml, min_confirm_observations=1)
            # Robot at (0, 0, yaw=0) looking along +X; right side is -Y, left side is +Y
            d_r1 = store.upsert_landmark("door", (2.5, -1.2), (0.0, 0.0), state="closed")
            d_r2 = store.upsert_landmark("door", (6.0, -1.2), (4.0, 0.0), state="open")
            d_r3 = store.upsert_landmark("door", (10.0, -1.2), (8.0, 0.0), state="open")
            d_l1 = store.upsert_landmark("door", (4.0, +1.2), (2.0, 0.0), state="closed")

            g_3r = store.find_goal("go to the third door on the right", robot_pose=(0.0, 0.0, 0.0))
            self.assertIsNotNone(g_3r)
            self.assertEqual(g_3r["landmark_id"], d_r3["id"])

            g_1l = store.find_goal("first door on the left", robot_pose=(0.0, 0.0, 0.0))
            self.assertIsNotNone(g_1l)
            self.assertEqual(g_1l["landmark_id"], d_l1["id"])

            g_2open_r = store.find_goal("second open door on the right", robot_pose=(0.0, 0.0, 0.0))
            self.assertIsNotNone(g_2open_r)
            self.assertEqual(g_2open_r["landmark_id"], d_r3["id"])

            # 2. Cropped visual descriptor + online visual loop closure + SE(2) alignment
            img = np.zeros((240, 320, 3), dtype=np.uint8)
            cv2.rectangle(img, (110, 40), (210, 200), (40, 140, 220), -1)
            cv2.rectangle(img, (125, 60), (195, 185), (20, 60, 110), 4)
            desc = extract_bbox_visual_descriptor(img, bbox_1000=[340, 160, 660, 840])
            self.assertIsNotNone(desc)
            self.assertEqual(len(desc), 64)

            d_r1["visual_desc"] = desc
            d_r1["first_seen_unix"] = time.time() - 60.0
            vlc = VisualLoopClosureMonitor(min_revisit_sec=15.0, min_drift_m=0.35, min_similarity=0.78)
            hit = vlc.check_revisit("door", (3.5, -1.4), desc, store.landmarks, time.time())
            self.assertIsNotNone(hit)
            self.assertEqual(hit["landmark_id"], d_r1["id"])
            self.assertGreater(hit["similarity"], 0.95)

            # SE(2) Procrustes recovers exact 10-deg rotation + (0.8, -0.4) translation
            th = math.radians(10.0)
            c, s = math.cos(th), math.sin(th)
            src_pts = [(1.0, 0.0), (5.0, 0.0), (5.0, 3.0)]
            dst_pts = [(c * x - s * y + 0.8, s * x + c * y - 0.4) for x, y in src_pts]
            se2 = solve_se2_alignment(src_pts, dst_pts)
            self.assertAlmostEqual(se2["dx"], 0.8, places=2)
            self.assertAlmostEqual(se2["dy"], -0.4, places=2)
            self.assertAlmostEqual(se2["dtheta_rad"], th, places=3)
            self.assertLess(se2["rmse_after_m"], 0.005)

            # 3. Post-map Manhattan alignment snaps a tilted -1.83 rad corridor onto exact -pi/2 (-1.571 rad)
            store.upsert_pathway((-2.0, 9.8), (-9.2, -17.3), yaw_rad=-1.83, length_m=28.1, width_m=2.1)
            store.save()
            pgm_path = tmp_dir / "room.pgm"
            map_yaml = tmp_dir / "room.yaml"
            grid = np.full((100, 100), 205, dtype=np.uint8)
            grid[40:60, 20:80] = 254
            cv2.imwrite(str(pgm_path), grid)
            map_yaml.write_text(
                yaml.safe_dump({"image": "room.pgm", "resolution": 0.05, "origin": [-10.0, -20.0, 0.0]}),
                encoding="utf-8",
            )
            res = align_slam_map_artifacts(map_yaml, sem_yaml)
            self.assertAlmostEqual(res["manhattan_snap_deg"], math.degrees(compute_manhattan_snap_angle(-1.83)), places=1)
            self.assertTrue(Path(res["out_map_yaml"]).exists())
            aligned_sem = yaml.safe_load(Path(res["out_semantic_yaml"]).read_text(encoding="utf-8"))
            self.assertAlmostEqual(aligned_sem["pathways"][0]["yaw_rad"], -math.pi * 0.5, places=2)

            # 4. Stage 2 NL station synonyms ('base station'), conversational filler stripping, list_navigable_goals & bare HITL replies
            stations_yaml = tmp_dir / "stations.yaml"
            stations_yaml.write_text(
                yaml.safe_dump({
                    "frame_id": "map",
                    "stations": {
                        0: {"id": 0, "name": "home_station", "goal_pose": {"x": 1.0, "y": -6.0, "yaw": 0.1}},
                        4: {"id": 4, "name": "station_4", "goal_pose": {"x": 0.9, "y": -12.6, "yaw": -0.2}},
                    },
                }),
                encoding="utf-8",
            )
            store.stations_yaml_path = stations_yaml
            g_base = store.find_goal("go to the base station")
            self.assertIsNotNone(g_base)
            self.assertEqual(g_base["label"], "home_station")
            g_s4 = store.find_goal("can you please walk to station 4 right now?")
            self.assertIsNotNone(g_s4)
            self.assertEqual(g_s4["label"], "station_4")
            nav_list = store.list_navigable_goals()
            self.assertTrue(any("home_station" in item for item in nav_list))
            self.assertTrue(any("station_4" in item for item in nav_list))

            from ros2_rviz.go2_vlm_node import parse_bare_human_decision
            self.assertEqual(parse_bare_human_decision("a"), "approve")
            self.assertEqual(parse_bare_human_decision(":a"), "approve")
            self.assertEqual(parse_bare_human_decision("yes"), "approve")
            self.assertEqual(parse_bare_human_decision("o"), "override_safe")
            self.assertEqual(parse_bare_human_decision("it is safe"), "override_safe")
            self.assertEqual(parse_bare_human_decision("h"), "mark_hazard")
            self.assertEqual(parse_bare_human_decision("hold"), "hold")
            self.assertIsNone(parse_bare_human_decision("what do you see?"))

            # 5. Multi-step compound mission splitting & visual search target parsing
            from ros2_rviz.go2_vlm_node import parse_visual_search_target, split_mission_steps
            steps1 = split_mission_steps("go to the home station and then find the nearest person and go near him.")
            self.assertEqual(steps1, ["go to the home station", "find the nearest person and go near him"])
            steps2 = split_mission_steps("go to station 1, then go to station 4, then return to base station")
            self.assertEqual(steps2, ["go to station 1", "go to station 4", "return to base station"])
            steps3 = split_mission_steps("go to the home station and find an open door")
            self.assertEqual(steps3, ["go to the home station", "find an open door"])
            vs_p = parse_visual_search_target("find the nearest person and go near him")
            self.assertIsNotNone(vs_p)
            self.assertEqual(vs_p["target"], "person")
            self.assertTrue(vs_p["approach"])
            self.assertGreaterEqual(vs_p["standoff_m"], 1.0)
            vs_d = parse_visual_search_target("look for an open door")
            self.assertIsNotNone(vs_d)
            self.assertEqual(vs_d["target"], "door")
            self.assertEqual(vs_d["state_filter"], "open")

            # 6. Sequential teleop-style relative commands + 'proceed to home station' + typo 'adn then'
            from ros2_rviz.go2_vlm_node import parse_relative_motion_cmd
            steps_tele = split_mission_steps(
                "turn left a little bit adn then proceed to home station and then find a nearest person and go near him."
            )
            self.assertEqual(
                steps_tele,
                ["turn left a little bit", "proceed to home station", "find a nearest person and go near him"],
            )
            steps_pron = split_mission_steps(
                "go to the home station and turn 180 degree and then find a person nearby and go to him."
            )
            self.assertEqual(
                steps_pron,
                ["go to the home station", "turn 180 degree", "find a person nearby and go to him"],
            )
            r_turn = parse_relative_motion_cmd("turn left a little bit")
            self.assertIsNotNone(r_turn)
            self.assertEqual(r_turn["kind"], "rotate")
            self.assertAlmostEqual(math.degrees(r_turn["dyaw_rad"]), 30.0, places=1)
            r_rot_r = parse_relative_motion_cmd("rotate right not too much")
            self.assertIsNotNone(r_rot_r)
            self.assertAlmostEqual(math.degrees(r_rot_r["dyaw_rad"]), -30.0, places=1)
            r_steps = parse_relative_motion_cmd("take 2 steps")
            self.assertIsNotNone(r_steps)
            self.assertEqual(r_steps["kind"], "translate")
            self.assertAlmostEqual(r_steps["dx_m"], 0.80, places=2)
            r_back = parse_relative_motion_cmd("back up a bit")
            self.assertIsNotNone(r_back)
            self.assertAlmostEqual(r_back["dx_m"], -0.45, places=2)
            self.assertIsNone(parse_relative_motion_cmd("proceed to home station"))
            g_proc = store.find_goal("proceed to home station")
            self.assertIsNotNone(g_proc)
            self.assertEqual(g_proc["label"], "home_station")

            # 7. Conditional fallback ('if not found') + auto visual search fallback for 'go to the second chair'
            from ros2_rviz.go2_vlm_node import split_conditional_fallback
            prim, fb = split_conditional_fallback("go to the near door and if not found find the near chair")
            self.assertEqual(prim, "go to the near door")
            self.assertEqual(fb, "find the near chair")
            vs_chair = parse_visual_search_target("go to the second chair", allow_go_verb=True)
            self.assertIsNotNone(vs_chair)
            self.assertEqual(vs_chair["target"], "chair")

    def test_door_visibility_and_slow_vlm_explorer(self) -> None:
        from ros2_rviz.go2_vlm_explorer import (
            analyze_doorway_gap_from_scan,
            compute_slow_vlm_explore_cmd,
            find_best_frontier_bearing,
            find_unvisited_lidar_doorways,
            pick_unvisited_open_door,
            plan_stride_distance_m,
            smooth_lidar_sectors,
        )
        from vlm.sensor_context import verify_and_filter_vlm_objects

        # 1. Grounded Qwen3-VL closed door on an oblique corridor wall (<= 5.5m) & wide open door pass verification,
        # while closed door in empty air (inf) is still rejected.
        ang_min, ang_inc = -math.pi, math.radians(1.0)
        # Oblique wall at ~3.0m with a 0.85m depth slope across +-20 deg
        ranges_oblique = [3.0 + 0.8 * math.sin(ang_min + i * ang_inc) for i in range(360)]
        kept_c = verify_and_filter_vlm_objects(
            [{"label": "door", "state": "closed", "x_norm": 0.5, "approx_dist_m": 2.9, "bbox_1000": [380, 120, 620, 900]}],
            ranges_oblique,
            ang_min,
            ang_inc,
        )
        self.assertEqual(len(kept_c), 1)
        self.assertEqual(kept_c[0]["state"], "closed")

        # Grounded wide open doorway: center looks deep (4.5m) through an open entrance flanked by 2.2m LiDAR doorframe walls
        ranges_open = [4.5 if abs(ang_min + i * ang_inc) <= math.radians(12.0) else 2.2 for i in range(360)]
        kept_o = verify_and_filter_vlm_objects(
            [{"label": "door", "state": "open", "x_norm": 0.5, "approx_dist_m": 2.6, "bbox_1000": [360, 100, 640, 920]}],
            ranges_open,
            ang_min,
            ang_inc,
        )
        self.assertEqual(len(kept_o), 1)
        self.assertEqual(kept_o[0]["state"], "open")

        # Closed door hallucinated in empty air (inf) must still be rejected
        ranges_empty = [float("inf") for _ in range(360)]
        kept_e = verify_and_filter_vlm_objects(
            [{"label": "door", "state": "closed", "x_norm": 0.5, "approx_dist_m": 2.5, "bbox_1000": [400, 200, 600, 800]}],
            ranges_empty,
            ang_min,
            ang_inc,
        )
        self.assertEqual(len(kept_e), 0)

        # 2. Frontier detection on a synthetic OccupancyGrid (robot at (0,0) facing +X, unknown ahead at x >= 2.5m)
        w, h, res = 80, 80, 0.1
        grid = np.full((h, w), -1, dtype=np.int16)
        grid[20:60, 20:65] = 0  # free office area x in [-2.0, +2.5], y in [-2.0, +2.0]
        grid[20, 20:65] = 100   # bottom wall
        grid[59, 20:65] = 100   # top wall
        grid[20:60, 20] = 100   # back wall behind robot
        f_hit = find_best_frontier_bearing(
            grid.ravel().tolist(), w, h, res, (-4.0, -4.0), (0.0, 0.0, 0.0)
        )
        self.assertIsNotNone(f_hit)
        fx, fy, fb = f_hit
        self.assertGreater(fx, 2.0)
        self.assertLess(abs(fb), 0.35)

        # 3. Slow VLM Autonomous Explorer safety shield & Walk-Pause-Scan cadence
        now_u = 1000.0
        clear_sectors = {"front": 3.0, "front_left": 2.5, "left": 2.0, "rear": 2.0, "right": 2.0, "front_right": 2.5}

        # 3a. IMU tilt >= 15 deg -> immediate full stop
        vx, vyaw, why = compute_slow_vlm_explore_cmd(
            clear_sectors, 16.5, None, 0.0, is_paused=False, initial_scan_active=False, now_unix=now_u
        )
        self.assertEqual((vx, vyaw, why), (0.0, 0.0, "SAFE_STOP_TILT"))

        # 3b. VLM hazard -> full stop
        hz_scene = {"timestamp": now_u, "cognitive_action": "SAFE_HOLD", "hazards": [{"type": "glass_barrier", "approx_dist_m": 1.4}]}
        vx, vyaw, why = compute_slow_vlm_explore_cmd(
            clear_sectors, 0.5, hz_scene, 0.0, is_paused=False, initial_scan_active=False, now_unix=now_u
        )
        self.assertEqual((vx, vyaw, why), (0.0, 0.0, "VLM_HAZARD_HOLD"))

        # 3c. Seated coworker off to side (x_norm=0.82) does NOT freeze robot; directly blocking person yields then bypasses
        side_person = {"timestamp": now_u, "projected_objects": [{"label": "person", "dist_m": 1.1, "x_norm": 0.82}]}
        vx, vyaw, why = compute_slow_vlm_explore_cmd(
            clear_sectors, 0.5, side_person, 0.0, is_paused=False, initial_scan_active=False, now_unix=now_u
        )
        self.assertGreater(vx, 0.40)

        blocking_person = {"timestamp": now_u, "projected_objects": [{"label": "person", "dist_m": 1.0, "x_norm": 0.50}]}
        vx, vyaw, why = compute_slow_vlm_explore_cmd(
            clear_sectors, 0.5, blocking_person, 0.0, is_paused=False, initial_scan_active=False, now_unix=now_u, person_blocked_sec=1.0
        )
        self.assertEqual((vx, vyaw, why), (0.0, 0.0, "VLM_PERSON_YIELD"))

        vx, vyaw, why = compute_slow_vlm_explore_cmd(
            clear_sectors, 0.5, blocking_person, 0.0, is_paused=False, initial_scan_active=False, now_unix=now_u, person_blocked_sec=3.0
        )
        self.assertEqual(vx, 0.0)
        self.assertGreater(abs(vyaw), 0.65)
        self.assertEqual(why, "VLM_PERSON_BYPASS_TURN")

        # 3d. Optional pause window -> (0, 0)
        vx, vyaw, why = compute_slow_vlm_explore_cmd(
            clear_sectors, 0.5, None, 0.0, is_paused=True, initial_scan_active=False, now_unix=now_u
        )
        self.assertEqual((vx, vyaw, why), (0.0, 0.0, "PAUSE_SCAN"))

        # 3e. Front obstacle < 0.72m -> crisp turn toward wider open side (0.72 rad/s); hysteresis latch prevents chatter at 0.85m
        blocked = {"front": 0.65, "front_left": 3.0, "left": 2.8, "rear": 2.0, "right": 0.6, "front_right": 0.7}
        vx, vyaw, why = compute_slow_vlm_explore_cmd(
            blocked, 0.5, None, 0.0, is_paused=False, initial_scan_active=False, now_unix=now_u
        )
        self.assertEqual(vx, 0.0)
        self.assertGreater(vyaw, 0.65)
        self.assertEqual(why, "LIDAR_AVOID_TURN")

        jitter_clear = {"front": 0.85, "front_left": 3.0, "left": 2.8, "rear": 2.0, "right": 0.6, "front_right": 0.7}
        vx, vyaw, why = compute_slow_vlm_explore_cmd(
            jitter_clear, 0.5, None, 0.0, now_unix=now_u, latched_turn_dir=1.0
        )
        self.assertEqual((vx, why), (0.0, "LIDAR_AVOID_TURN"))

        # 3f. Corridor dead-end -> committed CORRIDOR_UTURN; rolling median suppresses thin chair-leg spike
        dead_end = {"front": 0.60, "front_left": 0.90, "left": 0.90, "rear": 4.0, "right": 0.80, "front_right": 0.85}
        vx, vyaw, why = compute_slow_vlm_explore_cmd(dead_end, 0.5, None, 0.0, now_unix=now_u)
        self.assertEqual(vx, 0.0)
        self.assertEqual(why, "CORRIDOR_UTURN")
        med = smooth_lidar_sectors([{"front": 0.68}, {"front": 3.38}, {"front": 0.70}])
        self.assertAlmostEqual(med["front"], 0.70, places=2)

        # 3g. Strong VLM floor_path (40%) + clear corridor cruises briskly at 0.45 m/s; loop return works
        fp_scene = {
            "timestamp": now_u,
            "cognitive_action": "CONTINUE_AUTONOMOUS",
            "floor_path": {"polygon_area_fraction": 0.40, "polygon_center_uv": [0.46, 0.75]},
        }
        vx, vyaw, why = compute_slow_vlm_explore_cmd(
            clear_sectors, 0.5, fp_scene, 0.08, is_paused=False, initial_scan_active=False, now_unix=now_u
        )
        self.assertAlmostEqual(vx, 0.45, places=2)
        self.assertGreater(vyaw, 0.0)
        self.assertEqual(why, "VLM_CORRIDOR_CRUISE")

        vx, vyaw, why = compute_slow_vlm_explore_cmd(
            clear_sectors, 0.5, fp_scene, None, now_unix=now_u, loop_return_bearing_rad=0.10
        )
        self.assertAlmostEqual(vx, 0.45, places=2)
        self.assertEqual(why, "LOOP_RETURN_WALK")

        # 3h. VLM-sync AWAIT_VLM holds completely still; unvisited OPEN door drives through doorway; closed door turns away
        vx, vyaw, why = compute_slow_vlm_explore_cmd(
            clear_sectors, 0.5, fp_scene, 0.0, awaiting_vlm=True, now_unix=now_u
        )
        self.assertEqual((vx, vyaw, why), (0.0, 0.0, "AWAIT_VLM"))

        door_scene = {
            "timestamp": now_u,
            "known_open_doors": [{"id": 7, "position_xy": [2.5, 0.2], "approach_xy": [1.5, 0.2], "state": "open"}],
        }
        cand = pick_unvisited_open_door(door_scene, (0.0, 0.0, 0.0), entered_door_xys=[])
        self.assertIsNotNone(cand)
        self.assertGreater(cand["target_xy"][0], 3.4)  # Pushes 1.05m PAST the doorway into the room
        self.assertIsNone(pick_unvisited_open_door(door_scene, (0.0, 0.0, 0.0), entered_door_xys=[(2.5, 0.2)]))

        vx, vyaw, why = compute_slow_vlm_explore_cmd(
            clear_sectors, 0.5, door_scene, 0.2, now_unix=now_u, open_door_bearing_rad=0.10
        )
        self.assertGreater(vx, 0.30)
        self.assertEqual(why, "OPEN_DOOR_ENTRY")

        closed_scene = {
            "timestamp": now_u,
            "projected_objects": [{"label": "door", "state": "closed", "x_norm": 0.50, "dist_m": 1.3}],
        }
        vx, vyaw, why = compute_slow_vlm_explore_cmd(clear_sectors, 0.5, closed_scene, 0.0, now_unix=now_u)
        self.assertEqual((vx, why), (0.0, "VLM_CLOSED_DOOR_TURN"))

        self.assertAlmostEqual(plan_stride_distance_m(4.0, 0.35), 4.5, places=2)
        self.assertAlmostEqual(plan_stride_distance_m(1.2, 0.0), 1.4, places=2)

        # 3i. Narrow-doorway squeeze: 0.85m doorway at 1.0m clips wide front (0.68m) & jambs,
        # but raw /scan shows 4.0m deep gap across +-22 deg -> OPEN_DOOR_SQUEEZE instead of CORRIDOR_UTURN!
        scan_door = []
        for i in range(360):
            a = ang_min + i * ang_inc
            scan_door.append(4.0 if abs(a) <= math.radians(22.0) else 1.05)
        gap = analyze_doorway_gap_from_scan(scan_door, ang_min, ang_inc, target_bearing_rad=0.0)
        self.assertTrue(gap["valid_scan"])
        self.assertTrue(gap["gap_found"])
        self.assertGreater(gap["gap_width_m"], 0.70)
        self.assertGreater(gap["narrow_front_m"], 3.5)

        jamb_sectors = {"front": 0.68, "front_left": 0.65, "left": 0.90, "rear": 2.0, "right": 0.90, "front_right": 0.65}
        vx, vyaw, why = compute_slow_vlm_explore_cmd(
            jamb_sectors, 0.5, door_scene, 0.0, now_unix=now_u, open_door_bearing_rad=0.05, doorway_gap=gap
        )
        self.assertAlmostEqual(vx, 0.26, places=2)
        self.assertEqual(why, "OPEN_DOOR_SQUEEZE")

        # 3j. All-inf keepalive /scan -> LIDAR_KEEPALIVE_HOLD; VLM table/chair ahead -> VLM_FURNITURE_AVOID_TURN; stuck -> STUCK_BACKUP_RECOVERY
        keepalive_gap = analyze_doorway_gap_from_scan([float("inf")] * 360, ang_min, ang_inc)
        self.assertFalse(keepalive_gap["valid_scan"])
        vx, vyaw, why = compute_slow_vlm_explore_cmd(clear_sectors, 0.5, None, 0.0, scan_valid=False, now_unix=now_u)
        self.assertEqual((vx, vyaw, why), (0.0, 0.0, "LIDAR_KEEPALIVE_HOLD"))

        chair_scene = {
            "timestamp": now_u,
            "projected_objects": [{"label": "table", "state": "none", "x_norm": 0.50, "dist_m": 1.0, "bbox_1000": [320, 420, 680, 860]}],
        }
        vx, vyaw, why = compute_slow_vlm_explore_cmd(clear_sectors, 0.5, chair_scene, 0.0, now_unix=now_u)
        self.assertEqual((vx, why), (0.0, "VLM_FURNITURE_AVOID_TURN"))

        vx, vyaw, why = compute_slow_vlm_explore_cmd(clear_sectors, 0.5, None, 0.0, now_unix=now_u, stuck_recovery_phase="backup")
        self.assertLess(vx, -0.20)
        self.assertEqual(why, "STUCK_BACKUP_RECOVERY")

        # 3k. VisualLoopClosureMonitor rejects cross-door aliasing (|dtheta| > 25 deg or drift > 2.0m)
        from vlm.visual_align import VisualLoopClosureMonitor
        vlc = VisualLoopClosureMonitor()
        d_vec = [0.25] * 64
        lms = [
            {"id": 1, "label": "door", "persistence": "static", "position_xy": [0.0, 0.0], "first_seen_unix": 1.0, "visual_desc": d_vec},
            {"id": 2, "label": "door", "persistence": "static", "position_xy": [8.0, 0.0], "first_seen_unix": 1.0, "visual_desc": d_vec},
        ]
        self.assertIsNotNone(vlc.check_revisit("door", (0.6, 0.0), d_vec, lms, 100.0))
        # Bogus 3.5m distant match rejected by max_drift_m=2.0m
        self.assertIsNone(vlc.check_revisit("door", (3.5, 0.0), d_vec, lms, 100.0))
        # Bogus cross-door aliasing producing >25 deg SE2 yaw rotation rejected
        lms_rot = lms + [{"id": 3, "label": "door", "persistence": "static", "position_xy": [2.0, 0.0], "first_seen_unix": 1.0, "visual_desc": d_vec}]
        self.assertIsNone(vlc.check_revisit("door", (1.2, 1.5), d_vec, lms_rot, 100.0))

        # 3l. Perimeter wall-gap LiDAR doorway detection (+90 deg outside front camera FOV) rejects table legs & detects real wall gap!
        # Build 100x100 grid (0.1m res, origin (-5,-5)):
        # Hallway free space y in [-1.5, +1.1] (rows 35..61), thick perimeter wall at y=+1.1..+1.3 (rows 61..63),
        # 0.9m open door at x in [+1.0, +1.9] (cols 60..69), deep ray fan shooting out into gray exterior y=+1.3..+3.8 (rows 63..88),
        # PLUS two isolated 1-pixel table legs 0.85m apart inside the hallway at (0.0, 0.0) & (0.85, 0.0) that MUST be rejected!
        gw, gh, gres = 100, 100, 0.1
        g = np.full((gh, gw), -1, dtype=np.int16)
        g[35:61, 15:85] = 0       # explored hallway free space
        g[61:63, 15:85] = 100     # solid perimeter wall at y=+1.1..+1.2m
        g[61:63, 60:69] = 0       # 0.9m open doorway at x in [+1.0, +1.9]
        g[63:88, 62:67] = 0       # deep white LiDAR ray fan shooting 2.5m into gray unknown exterior!
        # Isolated table legs inside hallway (must NOT trigger false doorway!)
        g[48, 45] = 100
        g[48, 53] = 100
        side_door = find_unvisited_lidar_doorways(
            g.ravel().tolist(), gw, gh, gres, (-5.0, -5.0), (0.0, -0.5, 0.0), visited_bins={(0, -1)}
        )
        self.assertIsNotNone(side_door)
        self.assertEqual(side_door["source"], "lidar_doorway")
        self.assertGreater(side_door["door_xy"][1], 0.9)     # Found the REAL perimeter wall doorway, NOT the table legs at y=-0.2!
        self.assertGreater(side_door["target_xy"][1], 2.2)   # Target pushes deep into the adjoining room!

        # 3m. Gentle side-table repulsion glides smoothly forward instead of clipping Go2's 0.38m body when front is open
        side_leg_sectors = {"front": 2.0, "front_left": 0.48, "left": 0.48, "rear": 2.0, "right": 2.5, "front_right": 2.2}
        vx, vyaw, why = compute_slow_vlm_explore_cmd(side_leg_sectors, 0.5, None, 0.0, now_unix=now_u)
        self.assertGreater(vx, 0.35)
        self.assertLess(vyaw, -0.10)  # Gently steers right, away from left table leg!

        # 3n. Auto-headlight hysteresis turns LED ON in dark hallway (luma < 65) and OFF in bright room (luma > 105)
        import cv2
        from ros2_rviz.go2_vlm_node import evaluate_auto_headlight
        _, dark_jpg = cv2.imencode(".jpg", np.full((60, 80, 3), 25, dtype=np.uint8))
        _, bright_jpg = cv2.imencode(".jpg", np.full((60, 80, 3), 180, dtype=np.uint8))
        on, ds, bs, luma, chg = evaluate_auto_headlight(dark_jpg.tobytes(), False, 0, 0)
        self.assertFalse(on)
        self.assertEqual(ds, 1)
        on, ds, bs, luma, chg = evaluate_auto_headlight(dark_jpg.tobytes(), on, ds, bs)
        self.assertTrue(on)
        self.assertTrue(chg)
        for _ in range(3):
            on, ds, bs, luma, chg = evaluate_auto_headlight(bright_jpg.tobytes(), on, ds, bs)
        self.assertTrue(on)
        on, ds, bs, luma, chg = evaluate_auto_headlight(bright_jpg.tobytes(), on, ds, bs)
        self.assertFalse(on)
        self.assertTrue(chg)

        # 3o. Regression test: __MARK_OPEN_DOOR__ callback pins door[open] without crashing Go2SomaVLMNode
        import threading
        from types import SimpleNamespace
        from std_msgs.msg import String as RosString
        from vlm.semantic_map import SemanticMapStore
        from ros2_rviz.go2_vlm_node import Go2SomaVLMNode
        with tempfile.TemporaryDirectory() as td_door:
            sem_store = SemanticMapStore(Path(td_door) / "semantic_map.yaml")
            fused_called = []
            logged_errors = []
            dummy_node = SimpleNamespace(
                _lock=threading.Lock(),
                sem_map=sem_store,
                _publish_fused_map_cb=lambda: fused_called.append(True),
                get_logger=lambda: SimpleNamespace(info=lambda _m: None, error=lambda m: logged_errors.append(m)),
            )
            cmd_msg = RosString()
            cmd_msg.data = json.dumps({"command": "__MARK_OPEN_DOOR__", "door_xy": [1.2, 2.3], "approach_xy": [0.5, 1.5]})
            Go2SomaVLMNode._on_vlm_command(dummy_node, cmd_msg)
            self.assertEqual(logged_errors, [])
            self.assertEqual(len(fused_called), 1)
            self.assertEqual(len(sem_store.landmarks), 1)
            self.assertEqual(sem_store.landmarks[0]["label"], "door")
            self.assertEqual(sem_store.landmarks[0]["state"], "open")

        # 3p. Go2 physical footprint (nose=+0.36m, half_w=0.24m), doors-only squeeze (NO under-desk squeeze!),
        #     backtrack retreat when boxed in, and verified open-door entry!
        th_angles = np.linspace(-math.pi, math.pi, 360, endpoint=False)
        th_ranges = np.full(360, 0.58, dtype=np.float64)
        door_ray_mask = np.abs(th_angles) <= math.radians(46.0)
        th_ranges[door_ray_mask] = 5.5
        th_gap = analyze_doorway_gap_from_scan(
            th_ranges.tolist(), float(th_angles[0]), float(th_angles[1] - th_angles[0]), target_bearing_rad=0.0
        )
        self.assertTrue(th_gap["gap_found"])
        self.assertGreaterEqual(th_gap["gap_width_m"], 0.72)
        self.assertFalse(th_gap["front_bumper_blocked"])

        # Without a real door (open_door_bearing_rad=None) + VLM chair/table ahead -> NEVER squeezes into furniture!
        open_desk_sectors = {"front": 1.15, "front_left": 0.90, "front_right": 0.90, "left": 1.2, "right": 1.2, "rear": 2.0}
        chair_near_scene = {
            "timestamp": now_u,
            "cognitive_action": "CONTINUE_AUTONOMOUS",
            "projected_objects": [{"label": "chair", "state": "", "dist_m": 1.0, "x_norm": 0.5, "bbox_1000": [420, 500, 580, 820]}],
            "hazards": [],
        }
        vx_f, vy_f, why_f = compute_slow_vlm_explore_cmd(
            open_desk_sectors, 1.0, chair_near_scene, 0.05, now_unix=now_u, open_door_bearing_rad=None, doorway_gap=th_gap
        )
        self.assertEqual(why_f, "VLM_FURNITURE_AVOID_TURN")
        self.assertEqual(vx_f, 0.0)

        # Obstacle inside Go2's front LiDAR bumper box (x=0.45m, |y|<=0.19m -> only 9cm from LiDAR!) -> HARD LIDAR_BACKUP!
        bumper_ranges = np.full(360, 3.0, dtype=np.float64)
        bumper_ranges[np.abs(th_angles) <= math.radians(12.0)] = 0.45
        bumper_gap = analyze_doorway_gap_from_scan(
            bumper_ranges.tolist(), float(th_angles[0]), float(th_angles[1] - th_angles[0]), target_bearing_rad=0.0
        )
        self.assertTrue(bumper_gap["front_bumper_blocked"])
        self.assertTrue(bumper_gap["rear_clear"])
        vx_b, vy_b, why_b = compute_slow_vlm_explore_cmd(
            {"front": 0.45, "front_left": 1.5, "front_right": 1.5, "left": 1.5, "right": 1.5, "rear": 2.5},
            1.0, None, 0.0, now_unix=now_u, open_door_bearing_rad=0.0, doorway_gap=bumper_gap
        )
        self.assertEqual(why_b, "LIDAR_BACKUP")
        self.assertLess(vx_b, -0.20)

        # Boxed into tight chair/desk pocket (front=0.60m, tight sides 0.45m, clear rear) -> BACKTRACK_RETREAT backwards!
        boxed_sectors = {"front": 0.60, "front_left": 0.45, "front_right": 0.45, "left": 0.50, "right": 0.50, "rear": 2.5}
        vx_bt, vy_bt, why_bt = compute_slow_vlm_explore_cmd(
            boxed_sectors, 1.0, None, 0.0, now_unix=now_u, open_door_bearing_rad=None, doorway_gap=None
        )
        self.assertEqual(why_bt, "BACKTRACK_RETREAT")
        self.assertLess(vx_bt, -0.20)

        # Verified open door with clear bumper + wide jambs (>=0.56m) + NO furniture -> OPEN_DOOR_SQUEEZE!
        vx_sq, vy_sq, why_sq = compute_slow_vlm_explore_cmd(
            {"front": 0.68, "front_left": 0.58, "front_right": 0.58, "left": 0.70, "right": 0.70, "rear": 2.0},
            1.0, door_scene, 0.0, now_unix=now_u, open_door_bearing_rad=0.05, doorway_gap=th_gap
        )
        self.assertEqual(why_sq, "OPEN_DOOR_SQUEEZE")
        self.assertAlmostEqual(vx_sq, 0.26, places=2)

        # 3q. Long-LiDAR new-space discovery + strict VLM+LiDAR mutual agreement for doors!
        from ros2_rviz.go2_vlm_explorer import find_longest_clear_lidar_bearing
        ll_ranges = np.full(360, 2.0, dtype=np.float64)
        # Wide clear 8.5m unvisited corridor at +60 deg
        ll_mask = np.abs(th_angles - math.radians(60.0)) <= math.radians(20.0)
        ll_ranges[ll_mask] = 8.5
        ll_res = find_longest_clear_lidar_bearing(
            ll_ranges.tolist(), float(th_angles[0]), float(th_angles[1] - th_angles[0]), robot_xy_yaw=(0.0, 0.0, 0.0)
        )
        self.assertIsNotNone(ll_res)
        self.assertAlmostEqual(ll_res[0], math.radians(60.0), delta=0.25)
        self.assertGreaterEqual(ll_res[1], 8.0)

        # VLM-only grounded open door in wide-open room (NO LiDAR doorframe flanks) -> REJECTED!
        open_room_ranges = [4.5] * 360
        no_jamb_door = verify_and_filter_vlm_objects(
            [{"label": "door", "state": "open", "x_norm": 0.5, "approx_dist_m": 2.5, "bbox_1000": [380, 150, 620, 880]}],
            open_room_ranges,
            ang_min,
            ang_inc,
        )
        self.assertEqual(len(no_jamb_door), 0)
        # Same VLM open door WITH flanking LiDAR doorframe walls -> ACCEPTED (both VLM + LiDAR agree)!
        jamb_door_ranges = [1.8 if abs(ang_min + i * ang_inc) > math.radians(10.0) else 4.5 for i in range(360)]
        ok_jamb_door = verify_and_filter_vlm_objects(
            [{"label": "door", "state": "open", "x_norm": 0.5, "approx_dist_m": 2.5, "bbox_1000": [380, 150, 620, 880]}],
            jamb_door_ranges,
            ang_min,
            ang_inc,
        )
        self.assertEqual(len(ok_jamb_door), 1)
        self.assertEqual(ok_jamb_door[0]["state"], "open")

        # 3r. Dynamic VLM-confirmed straight hallway completion + front-paw 0.46m self-filter ghost rejection!
        from ros2_rviz.go2_rviz_bridge import extract_wall_points_odom, filter_robot_self_points
        paw_ghost = np.array([[0.46, 0.02, -0.18], [2.50, 0.0, 0.20]], dtype=np.float32)
        self.assertEqual(filter_robot_self_points(paw_ghost).shape[0], 1)
        self.assertEqual(extract_wall_points_odom(paw_ghost, robot_z=0.0).shape[0], 1)

        # VLM confirms empty straight hallway ahead (38% floor, narrow_front=3.5m) even with wide-cone wall graze (0.45m)
        # AND a rear frontier behind Go2 (+2.8 rad) -> MUST keep cruising forward to complete the corridor!
        hall_scene = {
            "timestamp": now_u,
            "cognitive_action": "CONTINUE_AUTONOMOUS",
            "floor_path": {"polygon_area_fraction": 0.38, "polygon_center_uv": [0.50, 0.72]},
            "projected_objects": [],
            "hazards": [],
        }
        hall_gap = {"valid_scan": True, "narrow_front_m": 3.5, "front_bumper_blocked": False, "rear_clear": True, "gap_found": True, "gap_width_m": 1.3}
        graze_sectors = {"front": 0.45, "front_left": 0.75, "front_right": 0.85, "left": 0.90, "right": 0.90, "rear": 4.0}
        vx_h, vy_h, why_h = compute_slow_vlm_explore_cmd(
            graze_sectors, 1.0, hall_scene, 2.8, now_unix=now_u, doorway_gap=hall_gap
        )
        self.assertEqual(why_h, "VLM_CORRIDOR_CRUISE")
        self.assertGreater(vx_h, 0.24)

        # 3s. Pass-1 visited_targets exclusion pushes frontier planner into large uncovered space instead of looping!
        # Grid 120x120 (0.1m res, origin (-6,-6)): free hallway x in [-5, +5], y in [-1, +1];
        # small frontier near already-visited target T1 at (-3.0, +1.0), vs LARGE uncovered room at (+3.5, +1.0..+5.5)
        fg = np.full((120, 120), -1, dtype=np.int16)
        fg[50:70, 10:110] = 0       # explored corridor y in [-1, +1]
        fg[70:74, 15:45] = 0        # small already-explored alcove around (-3.0, +1.2)
        f_pick = find_best_frontier_bearing(
            fg.ravel().tolist(), 120, 120, 0.1, (-6.0, -6.0), (0.0, 0.0, 0.0),
            visited_targets=[(-3.0, 1.0), (-2.0, 0.0)],
        )
        self.assertIsNotNone(f_pick)
        self.assertGreater(f_pick[0], 0.5)  # Picks the LARGE uncovered +X side, NOT the already-visited -X target!
        # Skipping that obstructed frontier (after 2 avoids) MUST immediately select an alternate open frontier!
        f_alt = find_best_frontier_bearing(
            fg.ravel().tolist(), 120, 120, 0.1, (-6.0, -6.0), (0.0, 0.0, 0.0),
            skipped_frontiers=[(f_pick[0], f_pick[1])],
        )
        self.assertIsNotNone(f_alt)
        self.assertGreaterEqual(math.hypot(f_alt[0] - f_pick[0], f_alt[1] - f_pick[1]), 2.4)

        # 3t. Wall-free BFS routing (for LOOP_RETURN / around-corner corridors) + wide rear-wall reverse safety!
        from ros2_rviz.go2_vlm_explorer import compute_grid_bfs_next_waypoint
        # L-shaped corridor: vertical shaft x in [0, 1.5], y in [0, 5]; top branch x in [0, 5], y in [3.5, 5]; solid wall blocking direct diagonal!
        bg = np.full((60, 60), 100, dtype=np.int16)
        bg[5:55, 5:20] = 0    # vertical hallway up +Y
        bg[38:53, 5:55] = 0   # horizontal hallway right +X
        wp = compute_grid_bfs_next_waypoint(bg.ravel().tolist(), 60, 60, 0.1, (0.0, 0.0), (1.2, 1.0), (4.8, 4.5))
        self.assertIsNotNone(wp)
        self.assertLess(wp[0], 2.2)      # Stays inside vertical hallway (does NOT steer straight through solid wall at x=2.5!)
        self.assertGreater(wp[1], 2.0)   # Heads up +Y toward the corner first!

        # Rear wall at 0.62m behind Go2 -> rear_clear MUST be False so Go2 never backs blindly into a wall!
        rw_ranges = np.full(360, 3.0, dtype=np.float64)
        rw_ranges[np.abs(th_angles) >= math.radians(160.0)] = 0.62
        rw_gap = analyze_doorway_gap_from_scan(rw_ranges.tolist(), float(th_angles[0]), float(th_angles[1] - th_angles[0]))
        self.assertFalse(rw_gap["rear_clear"])

        # Closed door on low cabinet / full blank wall rejected by geometry check; 1-frame closed door held pending
        bad_cab = verify_and_filter_vlm_objects(
            [{"label": "door", "state": "closed", "x_norm": 0.5, "approx_dist_m": 2.0, "bbox_1000": [400, 520, 600, 720]}],
            ranges_oblique,
            ang_min,
            ang_inc,
        )
        self.assertEqual(len(bad_cab), 0)
        bad_wall = verify_and_filter_vlm_objects(
            [{"label": "door", "state": "closed", "x_norm": 0.5, "approx_dist_m": 2.0, "bbox_1000": [100, 100, 900, 900]}],
            ranges_oblique,
            ang_min,
            ang_inc,
        )
        self.assertEqual(len(bad_wall), 0)

        from vlm.semantic_map import SemanticMapStore
        with tempfile.TemporaryDirectory() as tmp:
            store = SemanticMapStore(semantic_yaml_path=Path(tmp) / "sem.yaml", min_confirm_observations=2)
            r_closed_1 = store.upsert_landmark("door", (2.0, 0.0), (0.0, 0.0), state="closed")
            self.assertTrue(r_closed_1.get("pending_confirmation"))  # Single-frame closed door NOT pinned yet!
            r_closed_2 = store.upsert_landmark("door", (2.1, 0.0), (0.0, 0.0), state="closed")
            self.assertFalse(r_closed_2.get("pending_confirmation", False))
            # Flipping a confirmed CLOSED door back to OPEN requires 2 consecutive DISTINCT-pose (>=0.40m) open sightings!
            r_flip_1 = store.upsert_landmark("door", (2.1, 0.0), (0.0, 0.0), state="open")
            self.assertEqual(r_flip_1["state"], "closed")
            self.assertTrue(r_flip_1.get("open_flip_pending", False))
            r_flip_2 = store.upsert_landmark("door", (2.1, 0.0), (0.5, 0.0), state="open")
            self.assertEqual(r_flip_2["state"], "open")
            self.assertEqual(r_flip_2["state_change"], "closed->open")
            r_open_1 = store.upsert_landmark("door", (5.0, 0.0), (3.0, 0.0), state="open")
            self.assertFalse(r_open_1.get("pending_confirmation", False))  # Open door still pins on 1st sighting!
            # 3u. Close-up (<1.65m) VLM mislabeling of swung-open door leaf as 'closed' MUST NOT overwrite an OPEN door!
            r_close_flip = store.upsert_landmark("door", (5.2, 0.1), (4.4, 0.0), state="closed")
            self.assertEqual(r_close_flip["state"], "open")
            self.assertTrue(r_close_flip.get("close_up_closed_ignored", False))

        # Close-up VLM says door(closed) at 1.1m while LiDAR shoots 4.2m between jambs -> stays CLOSED + glass_suspect=True!
        close_jamb_ranges = [1.0 if abs(ang_min + i * ang_inc) >= math.radians(38.0) else 4.2 for i in range(360)]
        reclass_closed = verify_and_filter_vlm_objects(
            [{"label": "door", "state": "closed", "x_norm": 0.5, "approx_dist_m": 1.1, "bbox_1000": [350, 120, 650, 880]}],
            close_jamb_ranges,
            ang_min,
            ang_inc,
        )
        self.assertEqual(len(reclass_closed), 1)
        self.assertEqual(reclass_closed[0]["state"], "closed")
        self.assertTrue(reclass_closed[0].get("glass_suspect", False))

        # Glass door MUST ALWAYS remain closed even when LiDAR passes straight through it!
        from vlm.sensor_context import resolve_door_open_state
        self.assertEqual(resolve_door_open_state("glass_door", "closed", 0.5, 1.1, close_jamb_ranges, ang_min, ang_inc), "closed")
        # Recessed CLOSED door at 2.3m in a narrow corridor (side walls at 1.0m at +-44 deg) MUST stay CLOSED!
        recessed_closed_ranges = [1.0 if abs(ang_min + i * ang_inc) >= math.radians(38.0) else 2.3 for i in range(360)]
        self.assertEqual(resolve_door_open_state("door", "closed", 0.5, 1.3, recessed_closed_ranges, ang_min, ang_inc), "closed")

        # Standing in an open doorway threshold (front=0.54m jamb graze, narrow=3.8m, gap=0.81m) with false close-up
        # VLM door(closed) MUST walk straight through (NOT CORRIDOR_UTURN or VLM_CLOSED_DOOR_TURN)!
        jamb_sectors = {"front": 0.54, "front_left": 0.50, "front_right": 0.50, "left": 0.50, "right": 0.50, "rear": 3.0}
        open_thresh_gap = {
            "valid_scan": True, "narrow_front_m": 3.80, "front_bumper_blocked": False, "rear_clear": True,
            "gap_found": True, "gap_width_m": 0.81, "gap_bearing_rad": 0.02, "gap_center_front_m": 3.80,
        }
        false_closed_scene = {
            "timestamp": now_u,
            "cognitive_action": "CONTINUE_AUTONOMOUS",
            "floor_path": {"polygon_area_fraction": 0.17, "polygon_center_uv": [0.50, 0.72]},
            "projected_objects": [{"label": "door", "state": "closed", "x_norm": 0.50, "dist_m": 1.10}],
            "hazards": [],
        }
        vx_o, vy_o, why_o = compute_slow_vlm_explore_cmd(
            jamb_sectors, 1.0, false_closed_scene, 0.0, now_unix=now_u, doorway_gap=open_thresh_gap
        )
        self.assertGreater(vx_o, 0.20)
        self.assertNotIn(why_o, ("CORRIDOR_UTURN", "VLM_CLOSED_DOOR_TURN", "LIDAR_AVOID_TURN"))

        # Same LiDAR scan with a glass_door ahead MUST still turn away!
        glass_scene = dict(false_closed_scene, projected_objects=[{"label": "glass_door", "state": "closed", "x_norm": 0.50, "dist_m": 1.10}])
        vx_g, vy_g, why_g = compute_slow_vlm_explore_cmd(
            {"front": 2.5, "front_left": 1.5, "front_right": 1.5, "left": 1.5, "right": 1.5, "rear": 3.0},
            1.0, glass_scene, 0.0, now_unix=now_u, doorway_gap=open_thresh_gap
        )
        self.assertEqual(why_g, "VLM_CLOSED_DOOR_TURN")

        # 3v. Wide-open clear corridor straight ahead (front=3.3m, narrow=6.7m, gap=2.5m) with floor=0% and rear frontier
        # MUST keep walking forward (LONG_LIDAR_EXPLORE) instead of spinning 180 deg around (FRONTIER_WALK_TURN)!
        zero_floor_scene = {"timestamp": now_u, "cognitive_action": "CONTINUE_AUTONOMOUS", "projected_objects": [], "hazards": []}
        clear_corr_gap = {
            "valid_scan": True, "narrow_front_m": 6.70, "front_bumper_blocked": False, "rear_clear": True,
            "gap_found": True, "gap_width_m": 2.54, "gap_bearing_rad": 0.02, "gap_center_front_m": 6.70,
        }
        vx_c, vy_c, why_c = compute_slow_vlm_explore_cmd(
            {"front": 3.31, "front_left": 1.6, "front_right": 1.6, "left": 1.6, "right": 1.6, "rear": 3.0},
            1.0, zero_floor_scene, 2.4, now_unix=now_u, doorway_gap=clear_corr_gap, long_lidar_bearing_rad=0.05
        )
        self.assertEqual(why_c, "LONG_LIDAR_EXPLORE")
        self.assertGreater(vx_c, 0.30)

        # Noisy VLM door bearing (+0.72 rad) vs real LiDAR gap (-0.05 rad, gap=0.98m) stays in OPEN_DOOR_SQUEEZE centered on gap!
        noisy_door_gap = {
            "valid_scan": True, "narrow_front_m": 1.40, "front_bumper_blocked": False, "rear_clear": True,
            "gap_found": True, "gap_width_m": 0.98, "gap_bearing_rad": -0.05, "gap_center_front_m": 2.20,
        }
        vx_sq, vy_sq, why_sq = compute_slow_vlm_explore_cmd(
            {"front": 0.89, "front_left": 0.65, "front_right": 0.65, "left": 0.65, "right": 0.65, "rear": 3.0},
            1.0, zero_floor_scene, 0.0, now_unix=now_u, open_door_bearing_rad=0.72, doorway_gap=noisy_door_gap
        )
        self.assertEqual(why_sq, "OPEN_DOOR_SQUEEZE")
        self.assertGreater(vx_sq, 0.20)
        self.assertLess(abs(vy_sq), 0.15)

        # 3w. Raw VLM furniture obstacles (vlm_obstacles) catch chairs/tables even when 2D LiDAR shoots underneath!
        # Dense '5x chair' cluster with projected_objects=[] and floor=0% MUST trigger VLM_FURNITURE_AVOID_TURN!
        chair_cluster_scene = {
            "timestamp": now_u,
            "cognitive_action": "CONTINUE_AUTONOMOUS",
            "projected_objects": [],
            "vlm_obstacles": [
                {"label": "chair", "x_norm": 0.35, "approx_dist_m": 1.6, "bbox_1000": [220, 380, 480, 720]},
                {"label": "chair", "x_norm": 0.62, "approx_dist_m": 1.8, "bbox_1000": [500, 390, 740, 700]},
            ],
            "hazards": [],
        }
        vx_fc, vy_fc, why_fc = compute_slow_vlm_explore_cmd(
            {"front": 1.5, "front_left": 1.2, "front_right": 1.2, "left": 1.2, "right": 1.2, "rear": 3.0},
            1.0, chair_cluster_scene, 0.0, now_unix=now_u, doorway_gap=clear_corr_gap
        )
        self.assertEqual(why_fc, "VLM_FURNITURE_AVOID_TURN")
        self.assertEqual(vx_fc, 0.0)

        # Distant side chair (3.0m) in a clear hallway (floor=35%) MUST NOT falsely trigger furniture avoid!
        far_chair_scene = {
            "timestamp": now_u,
            "cognitive_action": "CONTINUE_AUTONOMOUS",
            "floor_path": {"polygon_area_fraction": 0.35, "polygon_center_uv": [0.50, 0.72]},
            "projected_objects": [],
            "vlm_obstacles": [{"label": "chair", "x_norm": 0.85, "approx_dist_m": 3.0, "bbox_1000": [760, 280, 940, 460]}],
            "hazards": [],
        }
        vx_ok, vy_ok, why_ok = compute_slow_vlm_explore_cmd(
            {"front": 3.0, "front_left": 1.5, "front_right": 1.5, "left": 1.5, "right": 1.5, "rear": 3.0},
            1.0, far_chair_scene, 0.0, now_unix=now_u, doorway_gap=clear_corr_gap
        )
        self.assertGreater(vx_ok, 0.30)

        # 3x. Never break latched LIDAR_AVOID_TURN (-0.72) into opposite FRONTIER_WALK_TURN (+0.72) while front=0.55m!
        vx_pp, vy_pp, why_pp = compute_slow_vlm_explore_cmd(
            {"front": 0.55, "front_left": 0.80, "front_right": 0.80, "left": 0.80, "right": 0.80, "rear": 3.0},
            1.0, zero_floor_scene, +1.8, now_unix=now_u, latched_turn_dir=-1.0, doorway_gap=open_thresh_gap
        )
        self.assertEqual(why_pp, "LIDAR_AVOID_TURN")
        self.assertLess(vy_pp, -0.5)

        # 3y. Never VLM_CORRIDOR_CRUISE back into already-visited space (forward_is_visited=True) when explore goal is elsewhere!
        vx_fv, vy_fv, why_fv = compute_slow_vlm_explore_cmd(
            {"front": 2.6, "front_left": 1.6, "front_right": 1.6, "left": 1.6, "right": 1.6, "rear": 3.0},
            1.0, hall_scene, +1.4, now_unix=now_u, doorway_gap=clear_corr_gap, forward_is_visited=True
        )
        self.assertEqual(why_fv, "FRONTIER_WALK_TURN")
        self.assertGreater(vy_fv, 0.5)

        # Stale VLM_FURNITURE_AVOID_TURN clears once Go2 has rotated >=0.45 rad away from the old VLM pose yaw!
        stale_furn_scene = dict(chair_cluster_scene, pose={"frame": "map", "x": 0.0, "y": 0.0, "yaw": 0.0})
        vx_sf, vy_sf, why_sf = compute_slow_vlm_explore_cmd(
            {"front": 2.5, "front_left": 1.5, "front_right": 1.5, "left": 1.5, "right": 1.5, "rear": 3.0},
            1.0, stale_furn_scene, 0.0, now_unix=now_u, doorway_gap=clear_corr_gap, robot_yaw_rad=0.60
        )
        self.assertNotEqual(why_sf, "VLM_FURNITURE_AVOID_TURN")
        self.assertGreater(vx_sf, 0.25)

    def test_lidar_vlm_fused_occupancy_grid(self) -> None:
        from vlm.semantic_map import fuse_lidar_vlm_occupancy_grid

        # 60x60 grid at 0.1m resolution covering [-3.0, +3.0] x [-3.0, +3.0]
        w, h, res = 60, 60, 0.1
        ox, oy = -3.0, -3.0
        grid = np.zeros((h, w), dtype=np.int8)
        # Unknown speckle band along y=0, x in [-1.0, +1.0], plus a solid LiDAR wall at x=2.0
        grid[30, 20:40] = -1
        grid[:, 50] = 100  # LiDAR wall at x = +2.0m

        landmarks = [
            {"label": "table", "category": "surface", "state": "none", "position_xy": [0.0, 1.5]},
            {"label": "door", "category": "door", "state": "closed", "position_xy": [-1.5, 0.0], "approach_xy": [-0.5, 0.0]},
            {"label": "door", "category": "door", "state": "open", "position_xy": [2.0, 0.0], "approach_xy": [1.0, 0.0]},
        ]
        hazards = [
            {"hazard_type": "glass_barrier", "center_xy": [0.0, -1.5], "radius_m": 0.50},
        ]
        pathways = [
            {"start_xy": [-1.0, 0.0], "end_xy": [1.0, 0.0], "width_m": 1.2},
        ]

        fused_flat, stats = fuse_lidar_vlm_occupancy_grid(
            grid.ravel().tolist(), w, h, res, (ox, oy), landmarks, hazards, pathways=pathways
        )
        fused = np.asarray(fused_flat, dtype=np.int8).reshape((h, w))

        self.assertEqual(stats["furniture_painted"], 1)
        self.assertEqual(stats["closed_doors_sealed"], 1)
        self.assertEqual(stats["open_doors_carved"], 1)
        self.assertEqual(stats["hazards_painted"], 1)
        self.assertEqual(stats["pathways_cleared"], 1)

        # Table at (0.0, 1.5) -> col=30, row=45 is occupied (90)
        self.assertEqual(int(fused[45, 30]), 90)
        # Closed door at (-1.5, 0.0) -> col=15, row=30 is sealed (100)
        self.assertEqual(int(fused[30, 15]), 100)
        # Open door at (2.0, 0.0) -> col=50, row=30 carved open (0), while wall at (2.0, 2.0) col=50, row=50 stays 100
        self.assertEqual(int(fused[30, 50]), 0)
        self.assertEqual(int(fused[50, 50]), 100)
        # Glass hazard at (0.0, -1.5) -> col=30, row=15 is painted (95)
        self.assertEqual(int(fused[15, 30]), 95)
        # Pathway unknown speckles along (0.0, 0.0) -> col=30, row=30 cleared to free (0)
        self.assertEqual(int(fused[30, 30]), 0)

    def test_staged_run_logs_saved_only_on_map_save(self) -> None:
        from scripts.finalize_run_logs import append_jsonl, clear_staging_logs, finalize_saved_run_logs

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            staging = tmp_dir / "staging"
            out_root = tmp_dir / "saved_runs"
            sem_yaml = tmp_dir / "semantic_map.yaml"
            sem_yaml.write_text(
                yaml.safe_dump({
                    "landmarks": [
                        {"id": 1, "label": "door", "state": "open", "position_xy": [2.0, 0.0]},
                        {"id": 2, "label": "door", "state": "closed", "position_xy": [5.0, 0.0]},
                        {"id": 3, "label": "table", "state": "none", "position_xy": [3.0, 1.0]},
                    ],
                    "temporary_landmarks": [{"id": 4, "label": "chair", "position_xy": [3.2, 1.2]}],
                    "hazard_zones": [{"id": 1, "hazard_type": "slippery_floor", "center_xy": [1.0, 0.0]}],
                    "pathways": [{"id": 1, "length_m": 6.2}],
                }),
                encoding="utf-8",
            )

            # 1. Aborted/unsaved run cleared before save -> nothing written to saved_runs/
            append_jsonl(staging / "vlm_events.jsonl", {"timestamp_unix": 1000.0, "latency_ms": 2500.0})
            clear_staging_logs(staging)
            self.assertIsNone(finalize_saved_run_logs("aborted", staging_dir=staging, out_root=out_root))
            self.assertFalse(out_root.exists())

            # 2. Active run staged -> finalized only when map is saved
            append_jsonl(
                staging / "lidar_imu_metrics.jsonl",
                {
                    "timestamp_unix": 2000.0,
                    "pose": {"frame": "map", "x": 0.0, "y": 0.0, "yaw": 0.0},
                    "imu": {"tilt_deg": 1.2, "slip_detected": False},
                    "lidar": {"min_range_m": 0.85, "sectors_m": {"front": 2.4}},
                },
            )
            append_jsonl(
                staging / "lidar_imu_metrics.jsonl",
                {
                    "timestamp_unix": 2010.0,
                    "pose": {"frame": "map", "x": 4.0, "y": 3.0, "yaw": 0.2},
                    "imu": {"tilt_deg": 4.5, "slip_detected": True},
                    "lidar": {"min_range_m": 0.55, "sectors_m": {"front": 1.1}},
                },
            )
            append_jsonl(
                staging / "vlm_events.jsonl",
                {
                    "timestamp_unix": 2005.0,
                    "vlm_seq": 1,
                    "latency_ms": 2400.0,
                    "room_type": "corridor",
                    "cognitive_action": "CONTINUE_AUTONOMOUS",
                    "confirmed_objects": [{"label": "door", "state": "open", "map_xy": [2.0, 0.0], "dist_m": 2.0}],
                    "lidar_rejected": 2,
                    "floor_path_area_frac": 0.35,
                },
            )
            append_jsonl(
                staging / "explorer_events.jsonl",
                {"timestamp_unix": 2006.0, "reason": "OPEN_DOOR_SQUEEZE", "cmd_vx": 0.28, "cmd_vyaw": 0.02, "front_m": 0.68},
            )

            run_dir = finalize_saved_run_logs("office", staging_dir=staging, out_root=out_root, semantic_yaml=sem_yaml)
            self.assertIsNotNone(run_dir)
            self.assertTrue((run_dir / "vlm_events.jsonl").exists())
            self.assertTrue((run_dir / "lidar_imu_metrics.jsonl").exists())
            self.assertTrue((run_dir / "explorer_events.jsonl").exists())
            self.assertTrue((run_dir / "semantic_map.yaml").exists())
            self.assertTrue((run_dir / "metrics_summary.json").exists())
            self.assertTrue((run_dir / "metrics_summary.md").exists())
            # Staging cleaned after archive so next run starts fresh
            self.assertFalse((staging / "vlm_events.jsonl").exists())

            summary = json.loads((run_dir / "metrics_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["map_name"], "office")
            self.assertAlmostEqual(summary["duration_sec"], 10.0, places=1)
            self.assertAlmostEqual(summary["trajectory"]["total_distance_m"], 5.0, places=2)
            self.assertEqual(summary["vlm"]["total_queries"], 1)
            self.assertEqual(summary["vlm"]["lidar_rejected_total"], 2)
            self.assertEqual(summary["vlm"]["confirmed_detections"]["door[open]"], 1)
            self.assertEqual(summary["lidar_imu"]["imu_slip_samples"], 1)
            self.assertAlmostEqual(summary["lidar_imu"]["front_clearance_min_m"], 1.1, places=2)
            self.assertEqual(summary["semantic_map"]["open_doors"], 1)
            self.assertEqual(summary["semantic_map"]["closed_doors"], 1)
            self.assertEqual(summary["explorer"]["state_counts"]["OPEN_DOOR_SQUEEZE"], 1)

    def test_vlm_go2_glass_door_furniture_dedup_and_handle_rule_bridge(self) -> None:
        from vlm.vlm_client import LlamaCppQwen3VLMClient, VLMConfig, extract_json_object

        # 1. Closed glass door maps to VERI-SOMA 'glass_door' + emits closed glass hazard,
        #    while near-identical duplicate chairs (IoU >= 0.90) are suppressed and adjacent narrow door strips merge.
        raw_arr = json.dumps([
            ["closed glass door", 200, 100, 750, 900],
            ["chair", 50, 500, 200, 800],
            ["chair", 52, 501, 201, 799],
            ["chair", 780, 500, 930, 800],
        ])
        parsed = extract_json_object(raw_arr)
        objs = parsed["objects"]
        glass_doors = [o for o in objs if o["label"] == "glass_door"]
        chairs = [o for o in objs if o["label"] == "chair"]
        self.assertEqual(len(glass_doors), 1)
        self.assertEqual(glass_doors[0]["state"], "closed")
        self.assertEqual(glass_doors[0].get("door_material"), "glass")
        self.assertEqual(len(chairs), 2)  # duplicate suppressed, separate neighbor kept
        self.assertEqual(parsed["object_quality"]["suppressed_count"], 1)
        self.assertTrue(any(h["type"] == "glass_door" for h in parsed["hazards"]))

        # 2. Adjacent narrow vertical door fragments merge via consolidate_door_fragments
        frag_arr = json.dumps([
            ["closed door", 300, 120, 420, 880],
            ["closed door", 425, 122, 545, 878],
        ])
        parsed_frag = extract_json_object(frag_arr)
        doors_frag = [o for o in parsed_frag["objects"] if o["label"] == "door"]
        self.assertEqual(len(doors_frag), 1)
        self.assertEqual(parsed_frag["door_assembly"]["group_count"], 1)

        # 3. LlamaCppQwen3VLMClient runs parallel CPU handle rule without extra VLM calls
        img = np.full((240, 320, 3), 180, dtype=np.uint8)
        calls = {"n": 0}

        class _FakeResp:
            def raise_for_status(self) -> None:
                pass

            def json(self) -> Dict[str, Any]:
                return {"choices": [{"finish_reason": "stop", "message": {"content": '[["open glass door",150,80,820,920]]'}}]}

        def _fake_post(*_a: Any, **_kw: Any) -> _FakeResp:
            calls["n"] += 1
            return _FakeResp()

        client = LlamaCppQwen3VLMClient(
            VLMConfig(backend="llama_cpp", base_url="http://127.0.0.1:18080", enable_handle_rule=True),
            post_fn=_fake_post,
        )
        res = client.query(img, "", "inspect")
        self.assertTrue(res.ok)
        self.assertEqual(calls["n"], 1)
        self.assertEqual(res.parsed["objects"][0]["label"], "glass_door")
        self.assertEqual(res.parsed["objects"][0]["state"], "open")
        self.assertIn("handle_rule", res.parsed)
        self.assertEqual(res.parsed["handle_rule"]["added_vlm_requests"], 0)
        self.assertFalse(res.parsed["handle_rule"]["waited_for_cpu"])


class DoorReclassificationTests(unittest.TestCase):
    def test_closed_door_never_promoted_by_lidar_sets_glass_suspect(self) -> None:
        from vlm.sensor_context import detect_glass_suspect_door, resolve_door_open_state, verify_and_filter_vlm_objects

        ang_min = -math.pi
        ang_inc = (2.0 * math.pi) / 360.0
        glass_scan = [1.1 if abs(ang_min + i * ang_inc) >= math.radians(34.0) else 4.5 for i in range(360)]
        self.assertEqual(resolve_door_open_state("door", "closed", 0.5, 1.2, glass_scan, ang_min, ang_inc), "closed")
        self.assertTrue(detect_glass_suspect_door("closed", 0.5, 1.2, glass_scan, ang_min, ang_inc))
        verified = verify_and_filter_vlm_objects(
            [{"label": "door", "state": "closed", "x_norm": 0.5, "approx_dist_m": 1.2, "bbox_1000": [320, 120, 680, 880]}],
            glass_scan,
            ang_min,
            ang_inc,
        )
        self.assertEqual(len(verified), 1)
        self.assertEqual(verified[0]["state"], "closed")
        self.assertTrue(verified[0].get("glass_suspect"))

    def test_inverse_far_closed_flipped_by_close_vlm_open(self) -> None:
        from vlm.semantic_map import SemanticMapStore

        with tempfile.TemporaryDirectory() as tmp:
            store = SemanticMapStore(semantic_yaml_path=Path(tmp) / "sem.yaml", min_confirm_observations=1)
            d0 = store.upsert_landmark("door", (4.0, 0.0), (0.0, 0.0), state="closed", now_unix=1000.0)
            self.assertEqual(d0["state"], "closed")
            self.assertAlmostEqual(d0["state_confidence"], 0.35, places=2)
            # Close-range (<1.5 m) fresh VLM 'open' overrides far (4 m) 'closed' immediately
            d1 = store.upsert_landmark("door", (4.0, 0.0), (2.9, 0.0), state="open", now_unix=1010.0)
            self.assertEqual(d1["state"], "open")
            self.assertEqual(d1["state_change"], "closed->open")
            self.assertAlmostEqual(d1["state_confidence"], 1.0, places=2)

    def test_distinct_pose_streak_and_same_pose_ignored(self) -> None:
        from vlm.semantic_map import SemanticMapStore

        with tempfile.TemporaryDirectory() as tmp:
            store = SemanticMapStore(semantic_yaml_path=Path(tmp) / "sem.yaml", min_confirm_observations=1)
            # Pin closed at close range (conf=1.0)
            store.upsert_landmark("door", (4.0, 0.0), (3.0, 0.0), state="closed", now_unix=1000.0)
            # First open read at (2.0, 0.0) -> pending (streak=1)
            r1 = store.upsert_landmark("door", (4.0, 0.0), (2.0, 0.0), state="open", now_unix=1005.0)
            self.assertEqual(r1["state"], "closed")
            self.assertTrue(r1.get("open_flip_pending"))
            # Repeat from nearly same pose (<0.40 m) -> ignored (streak unchanged at 1)
            r2 = store.upsert_landmark("door", (4.0, 0.0), (2.15, 0.05), state="open", now_unix=1008.0)
            self.assertEqual(r2["state"], "closed")
            self.assertEqual(r2.get("_state_flip_streak"), 1)
            # Distinct pose (>=0.40 m away) -> streak=2 -> flips to open!
            r3 = store.upsert_landmark("door", (4.0, 0.0), (2.55, 0.0), state="open", now_unix=1012.0)
            self.assertEqual(r3["state"], "open")
            self.assertEqual(r3["state_change"], "closed->open")

    def test_intervening_closed_resets_open_streak(self) -> None:
        from vlm.semantic_map import SemanticMapStore

        with tempfile.TemporaryDirectory() as tmp:
            store = SemanticMapStore(semantic_yaml_path=Path(tmp) / "sem.yaml", min_confirm_observations=1)
            store.upsert_landmark("door", (4.0, 0.0), (3.0, 0.0), state="closed", now_unix=1000.0)
            r1 = store.upsert_landmark("door", (4.0, 0.0), (2.0, 0.0), state="open", now_unix=1005.0)
            self.assertEqual(r1["state"], "closed")
            # Intervening closed read resets pending open streak
            r_mid = store.upsert_landmark("door", (4.0, 0.0), (2.2, 0.0), state="closed", now_unix=1008.0)
            self.assertIsNone(r_mid.get("_state_flip_streak"))
            # Next open from distinct pose starts streak back at 1 (still closed!)
            r2 = store.upsert_landmark("door", (4.0, 0.0), (1.5, 0.0), state="open", now_unix=1012.0)
            self.assertEqual(r2["state"], "closed")
            self.assertEqual(r2.get("_state_flip_streak"), 1)

    def test_glass_suspect_immune_to_staleness_decay_and_open_glass_carveout(self) -> None:
        from vlm.semantic_map import DOOR_STATE_STALE_SEC, SemanticMapStore

        with tempfile.TemporaryDirectory() as tmp:
            store = SemanticMapStore(semantic_yaml_path=Path(tmp) / "sem.yaml", min_confirm_observations=1)
            d0 = store.upsert_landmark("door", (4.0, 0.0), (2.2, 0.0), state="closed", glass_suspect=True, now_unix=1000.0)
            self.assertTrue(d0.get("glass_suspect"))
            # Even after >180 s staleness, a far (4 m, conf=0.35) open misread MUST NOT flip a glass_suspect door!
            d_stale_far = store.upsert_landmark(
                "door", (4.0, 0.0), (0.0, 0.0), state="open", now_unix=1000.0 + DOOR_STATE_STALE_SEC + 30.0
            )
            self.assertEqual(d_stale_far["state"], "closed")
            # Reset streak via closed, then verify explicit close-range (<1.5 m) 'open glass door' carve-out DOES flip it!
            store.upsert_landmark("door", (4.0, 0.0), (2.0, 0.0), state="closed", glass_suspect=True, now_unix=1250.0)
            d_close_glass = store.upsert_landmark(
                "door", (4.0, 0.0), (3.0, 0.0), state="open", door_material="glass", now_unix=1260.0
            )
            self.assertEqual(d_close_glass["state"], "open")
            self.assertFalse(d_close_glass.get("glass_suspect", False))

    def test_non_glass_staleness_decay_allows_recheck(self) -> None:
        from vlm.semantic_map import DOOR_STATE_STALE_SEC, SemanticMapStore

        with tempfile.TemporaryDirectory() as tmp:
            store = SemanticMapStore(semantic_yaml_path=Path(tmp) / "sem.yaml", min_confirm_observations=1)
            store.upsert_landmark("door", (4.0, 0.0), (3.0, 0.0), state="closed", glass_suspect=False, now_unix=1000.0)
            # After >180 s staleness, non-glass door decays eff_prev_conf to 0.30 -> fresh far open (0.35) can re-open it
            d_recheck = store.upsert_landmark(
                "door", (4.0, 0.0), (0.0, 0.0), state="open", now_unix=1000.0 + DOOR_STATE_STALE_SEC + 10.0
            )
            self.assertEqual(d_recheck["state"], "open")

    def test_symmetric_open_to_closed_confidence_and_handle_rule(self) -> None:
        from vlm.semantic_map import SemanticMapStore

        with tempfile.TemporaryDirectory() as tmp:
            store = SemanticMapStore(semantic_yaml_path=Path(tmp) / "sem.yaml", min_confirm_observations=1)
            # Confirmed open at close range (0.8 m -> conf=1.0)
            store.upsert_landmark("door", (4.0, 0.0), (3.2, 0.0), state="open", now_unix=1000.0)
            # Single far (4.0 m -> conf=0.35) closed read MUST NOT flip immediately
            d_far = store.upsert_landmark("door", (4.0, 0.0), (0.0, 0.0), state="closed", now_unix=1005.0)
            self.assertEqual(d_far["state"], "open")
            self.assertTrue(d_far.get("state_flip_pending"))
            # Immediate flip when cpu_joined_handle_pair_rule fires (even at close range!)
            d_handle = store.upsert_landmark(
                "door", (4.0, 0.0), (3.0, 0.0), state="closed",
                door_state_source="cpu_joined_handle_pair_rule", now_unix=1010.0,
            )
            self.assertEqual(d_handle["state"], "closed")
            self.assertEqual(d_handle["state_change"], "open->closed")
            # Immediate flip for explicit glass_door(closed) as well
            store.upsert_landmark("glass_door", (8.0, 0.0), (7.2, 0.0), state="open", now_unix=1000.0)
            g_closed = store.upsert_landmark("glass_door", (8.0, 0.0), (7.0, 0.0), state="closed", now_unix=1005.0)
            self.assertEqual(g_closed["state"], "closed")


class DoorCommitAndFurnitureGuardTests(unittest.TestCase):
    def test_wall_normal_estimation_and_mirrored_approach_sign(self) -> None:
        from ros2_rviz.go2_vlm_explorer import estimate_door_normal_yaw

        # Horizontal wall along y=0 (x in [-1.5, +1.5]), door opening at (0.0, 0.0)
        w, h, res = 80, 80, 0.05
        ox, oy = -2.0, -2.0
        grid = np.zeros((h, w), dtype=np.int16)
        r_wall = int(round((0.0 - oy) / res))
        for c in range(w):
            wx = ox + (c + 0.5) * res
            if abs(wx) >= 0.45 and abs(wx) <= 1.2:
                grid[r_wall, c] = 100
        # Oblique corridor approach from (-0.8, -0.8) -> wall normal MUST point +Y (+pi/2), not 45 deg!
        yaw_corridor = estimate_door_normal_yaw((0.0, 0.0), (-0.8, -0.8), grid.ravel(), w, h, res, (ox, oy))
        self.assertAlmostEqual(yaw_corridor, math.pi / 2.0, delta=0.12)
        # Mirrored approach from inside room (0.8, +0.8) -> wall normal flips to -Y (-pi/2)
        yaw_room = estimate_door_normal_yaw((0.0, 0.0), (0.8, 0.8), grid.ravel(), w, h, res, (ox, oy))
        self.assertAlmostEqual(yaw_room, -math.pi / 2.0, delta=0.12)

    def test_commit_box_corridor_lateral_exclusion_and_double_door_scaling(self) -> None:
        from ros2_rviz.go2_vlm_explorer import is_in_door_commit_zone

        # Door at (0, 0) with normal pointing +X (0 rad)
        # Robot beside door in corridor (s_along=-0.4, s_lat=0.90) MUST NOT enter standard 0.9m door commit box!
        inside_side, s_a, s_l = is_in_door_commit_zone((-0.4, 0.90), (0.0, 0.0), 0.0, door_width_m=0.90)
        self.assertFalse(inside_side)
        self.assertAlmostEqual(s_a, -0.4, places=2)
        self.assertAlmostEqual(s_l, 0.90, places=2)
        # Robot centered on approach (-0.6, 0.1) IS inside commit box
        inside_ok, _, _ = is_in_door_commit_zone((-0.6, 0.1), (0.0, 0.0), 0.0, door_width_m=0.90)
        self.assertTrue(inside_ok)
        # Wide double door (1.6 m -> half_w = 0.95 m) accepts s_lat = 0.85 m while narrow door rejected it
        inside_wide, _, _ = is_in_door_commit_zone((-0.4, 0.85), (0.0, 0.0), 0.0, door_width_m=1.60)
        self.assertTrue(inside_wide)

    def test_commit_box_high_water_mark_progress_and_absolute_cap(self) -> None:
        from ros2_rviz.go2_vlm_explorer import (
            DOOR_COMMIT_MAX_SEC,
            DOOR_COMMIT_STALL_TIMEOUT_SEC,
            DoorCommitTracker,
        )

        tr = DoorCommitTracker()
        tr.start((0.0, 0.0), 0.0, (-0.80, 0.0), now_mono=100.0)
        # Back-and-forth jitter (-0.80 -> -0.70 -> -0.78 -> -0.65) MUST NOT reset stall timer!
        c1, o1, _ = tr.update((-0.70, 0.0), now_mono=103.0)
        self.assertTrue(c1)
        self.assertEqual(o1, "committed")
        c2, o2, _ = tr.update((-0.78, 0.0), now_mono=106.0)
        self.assertTrue(c2)
        c3, o3, _ = tr.update((-0.65, 0.0), now_mono=100.0 + DOOR_COMMIT_STALL_TIMEOUT_SEC + 0.5)
        self.assertFalse(c3)
        self.assertEqual(o3, "timeout_stall")

        # True high-water-mark progress (+0.25 m steps) resets stall timer until crossing or hitting 20s absolute cap
        tr2 = DoorCommitTracker()
        tr2.start((0.0, 0.0), 0.0, (-0.80, 0.0), now_mono=200.0)
        c_ok, _, _ = tr2.update((-0.55, 0.0), now_mono=206.0)
        self.assertTrue(c_ok)
        c_ok2, _, _ = tr2.update((-0.30, 0.0), now_mono=212.0)
        self.assertTrue(c_ok2)
        c_cap, o_cap, _ = tr2.update((-0.05, 0.0), now_mono=200.0 + DOOR_COMMIT_MAX_SEC + 0.5)
        self.assertFalse(c_cap)
        self.assertEqual(o_cap, "timeout_max")

    def test_commit_box_s_along_positive_ignores_closed_flip_but_honors_bumper(self) -> None:
        from ros2_rviz.go2_vlm_explorer import DoorCommitTracker, compute_slow_vlm_explore_cmd

        tr = DoorCommitTracker()
        tr.start((0.0, 0.0), 0.0, (-0.50, 0.0), now_mono=10.0)
        # Before crossing (s_along <= 0): closed_flip aborts immediately
        c_pre, o_pre, _ = tr.update((-0.20, 0.0), now_mono=11.0, closed_flip=True, front_m=1.5)
        self.assertFalse(c_pre)
        self.assertEqual(o_pre, "reclassified_closed")

        # Past threshold (s_along > 0, front >= 0.45 m): closed_flip does NOT abort mid-threshold
        tr.start((0.0, 0.0), 0.0, (0.20, 0.0), now_mono=20.0)
        c_post, o_post, _ = tr.update((0.25, 0.0), now_mono=21.0, closed_flip=True, front_m=1.2)
        self.assertTrue(c_post)
        self.assertEqual(o_post, "committed")

        # Hard chin_bumper ALWAYS preempts even when s_along > 0!
        c_bmp, o_bmp, _ = tr.update((0.30, 0.0), now_mono=22.0, safety_trigger="chin_bumper", closed_flip=True, front_m=0.35)
        self.assertFalse(c_bmp)
        self.assertEqual(o_bmp, "safety_abort:chin_bumper")

        # Also verify compute_slow_vlm_explore_cmd with commit_past_threshold=True ignores VLM_CLOSED_DOOR_TURN
        now_u = 1700000000.0
        closed_scene = {
            "timestamp": now_u, "cognitive_action": "CONTINUE_AUTONOMOUS",
            "floor_path": {"polygon_area_fraction": 0.25, "polygon_center_uv": [0.50, 0.72]},
            "projected_objects": [{"label": "door", "state": "closed", "x_norm": 0.50, "dist_m": 1.2}],
            "hazards": [],
        }
        clear_gap = {"valid_scan": True, "narrow_front_m": 1.4, "front_bumper_blocked": False, "rear_clear": True, "gap_found": False, "gap_width_m": 0.0}
        vx_p, _, why_p = compute_slow_vlm_explore_cmd(
            {"front": 1.4, "front_left": 1.2, "front_right": 1.2, "left": 1.2, "right": 1.2, "rear": 2.0},
            1.0, closed_scene, 0.0, now_unix=now_u, doorway_gap=clear_gap, commit_past_threshold=True,
        )
        self.assertNotEqual(why_p, "VLM_CLOSED_DOOR_TURN")
        self.assertGreater(vx_p, 0.0)

    def test_commit_box_safety_cooldown_cap_and_abort_cleanup(self) -> None:
        from ros2_rviz.go2_vlm_explorer import DoorCommitTracker, MAX_SAFETY_ABORTS_PER_DOOR_COUNT

        tr = DoorCommitTracker()
        aborts = 0
        for i in range(MAX_SAFETY_ABORTS_PER_DOOR_COUNT):
            tr.start((0.0, 0.0), 0.0, (-0.5, 0.0), now_mono=10.0 + i * 20.0, prior_safety_aborts=aborts)
            c, out, _ = tr.update((-0.4, 0.0), now_mono=11.0 + i * 20.0, safety_trigger="tilt")
            self.assertFalse(c)
            self.assertEqual(out, "safety_abort:tilt")
            self.assertFalse(tr.active)
            aborts = tr.safety_aborts
        self.assertEqual(aborts, MAX_SAFETY_ABORTS_PER_DOOR_COUNT)

    def test_furniture_guard_boundaries_narrow_front_floor(self) -> None:
        from ros2_rviz.go2_vlm_explorer import (
            FURN_BLOCK_FLOOR_FRAC,
            FURN_BLOCK_FRONT_M,
            FURN_BLOCK_NARROW_M,
            FurnitureGuardState,
        )

        g = FurnitureGuardState(persist_frames=1)
        # All three at/above threshold -> NOT blocked
        self.assertFalse(g.evaluate_path_blocked(FURN_BLOCK_NARROW_M, FURN_BLOCK_FRONT_M, FURN_BLOCK_FLOOR_FRAC))
        self.assertFalse(g.evaluate_path_blocked(FURN_BLOCK_NARROW_M + 0.05, FURN_BLOCK_FRONT_M + 0.05, FURN_BLOCK_FLOOR_FRAC + 0.02))
        # Each variable just below threshold triggers path_blocked
        self.assertTrue(g.evaluate_path_blocked(FURN_BLOCK_NARROW_M - 0.01, FURN_BLOCK_FRONT_M + 0.5, FURN_BLOCK_FLOOR_FRAC + 0.1))
        self.assertTrue(g.evaluate_path_blocked(FURN_BLOCK_NARROW_M + 0.5, FURN_BLOCK_FRONT_M - 0.01, FURN_BLOCK_FLOOR_FRAC + 0.1))
        self.assertTrue(g.evaluate_path_blocked(FURN_BLOCK_NARROW_M + 0.5, FURN_BLOCK_FRONT_M + 0.5, FURN_BLOCK_FLOOR_FRAC - 0.01))

    def test_furniture_guard_hysteresis_and_asymmetric_persistence(self) -> None:
        from ros2_rviz.go2_vlm_explorer import FurnitureGuardState

        g = FurnitureGuardState()
        # 1st noisy blocked frame MUST NOT trigger (persist_frames=2)
        self.assertFalse(g.update(True, narrow_front_m=1.20, front_m=1.00, floor_area_frac=0.10))
        # 2nd consecutive blocked frame triggers!
        self.assertTrue(g.update(True, narrow_front_m=1.20, front_m=1.00, floor_area_frac=0.10))
        # Inside hysteresis band (1.10 <= front=1.20 < 1.30, 1.50 <= narrow=1.60 < 1.70, 0.20 <= floor=0.22 < 0.25): stays active!
        self.assertTrue(g.update(True, narrow_front_m=1.60, front_m=1.20, floor_area_frac=0.22))
        # Above ALL release thresholds -> instant 1-frame release (intentional asymmetry)!
        self.assertFalse(g.update(True, narrow_front_m=1.75, front_m=1.35, floor_area_frac=0.28))


class TwoPhaseExplorerAndReplayTests(unittest.TestCase):
    """Commit 3 unit tests (#15-#25): pure-function phase SM, DeferredDoorQueue, legacy parity,
    parametrized safety shields, single-source log summary, and relative-time corridor replay fixture."""

    def test_phase_sm_macro_to_exploit_on_no_frontier_and_reset(self) -> None:
        from ros2_rviz.go2_vlm_explorer import (
            MACRO_NO_FRONTIER_SEC,
            MACRO_NO_NEW_TARGET_SEC,
            step_explore_phase,
        )

        # Just below threshold -> stays MACRO_EXPLORE
        p1, r1 = step_explore_phase(
            "MACRO_EXPLORE",
            elapsed_sec=120.0,
            max_duration_sec=600.0,
            est_return_sec=40.0,
            no_frontier_sec=MACRO_NO_FRONTIER_SEC - 0.5,
            since_new_target_sec=MACRO_NO_NEW_TARGET_SEC + 2.0,
            queued_doors_count=2,
            has_active_door=False,
        )
        self.assertEqual((p1, r1), ("MACRO_EXPLORE", None))

        # Brief frontier reappearance resets no_frontier_sec to 0 -> stays MACRO_EXPLORE
        p_rst, r_rst = step_explore_phase(
            "MACRO_EXPLORE",
            elapsed_sec=130.0,
            max_duration_sec=600.0,
            est_return_sec=40.0,
            no_frontier_sec=0.0,
            since_new_target_sec=25.0,
            queued_doors_count=2,
            has_active_door=False,
        )
        self.assertEqual((p_rst, r_rst), ("MACRO_EXPLORE", None))

        # Both timers hold & queue non-empty & budget sufficient -> GAP_EXPLOIT
        p2, r2 = step_explore_phase(
            "MACRO_EXPLORE",
            elapsed_sec=145.0,
            max_duration_sec=600.0,
            est_return_sec=40.0,
            no_frontier_sec=MACRO_NO_FRONTIER_SEC,
            since_new_target_sec=MACRO_NO_NEW_TARGET_SEC,
            queued_doors_count=2,
            has_active_door=False,
        )
        self.assertEqual(p2, "GAP_EXPLOIT")
        self.assertEqual(r2, "macro_frontiers_exhausted")

        # No reverse transition from GAP_EXPLOIT back to MACRO_EXPLORE even if frontiers appear
        p3, r3 = step_explore_phase(
            "GAP_EXPLOIT",
            elapsed_sec=150.0,
            max_duration_sec=600.0,
            est_return_sec=40.0,
            no_frontier_sec=0.0,
            since_new_target_sec=0.0,
            queued_doors_count=1,
            has_active_door=False,
        )
        self.assertEqual((p3, r3), ("GAP_EXPLOIT", None))

    def test_phase_sm_55pct_empty_queue_stays_macro(self) -> None:
        from ros2_rviz.go2_vlm_explorer import MACRO_TIME_FRAC_TO_EXPLOIT, step_explore_phase

        # At 55% elapsed with empty queue -> stays MACRO_EXPLORE
        p_empty, r_empty = step_explore_phase(
            "MACRO_EXPLORE",
            elapsed_sec=MACRO_TIME_FRAC_TO_EXPLOIT * 600.0 + 5.0,
            max_duration_sec=600.0,
            est_return_sec=45.0,
            no_frontier_sec=0.0,
            since_new_target_sec=2.0,
            queued_doors_count=0,
            has_active_door=False,
        )
        self.assertEqual((p_empty, r_empty), ("MACRO_EXPLORE", None))

        # Once a door is queued at >=55% with enough budget -> transitions to GAP_EXPLOIT
        p_q, r_q = step_explore_phase(
            "MACRO_EXPLORE",
            elapsed_sec=MACRO_TIME_FRAC_TO_EXPLOIT * 600.0 + 5.0,
            max_duration_sec=600.0,
            est_return_sec=45.0,
            no_frontier_sec=0.0,
            since_new_target_sec=2.0,
            queued_doors_count=1,
            has_active_door=False,
        )
        self.assertEqual(p_q, "GAP_EXPLOIT")
        self.assertEqual(r_q, "macro_time_fraction_reached")

    def test_phase_sm_min_door_budget_skips_exploit_to_return(self) -> None:
        from ros2_rviz.go2_vlm_explorer import (
            GAP_MIN_DOOR_BUDGET_SEC,
            MACRO_NO_FRONTIER_SEC,
            MACRO_NO_NEW_TARGET_SEC,
            step_explore_phase,
        )

        # rem_time = 60 s, est_return = 40 s -> only 20 s < GAP_MIN_DOOR_BUDGET_SEC (25 s) -> straight to LOOP_RETURN!
        p, why = step_explore_phase(
            "MACRO_EXPLORE",
            elapsed_sec=540.0,
            max_duration_sec=600.0,
            est_return_sec=40.0,
            no_frontier_sec=MACRO_NO_FRONTIER_SEC + 1.0,
            since_new_target_sec=MACRO_NO_NEW_TARGET_SEC + 1.0,
            queued_doors_count=3,
            has_active_door=False,
        )
        self.assertLess(600.0 - 540.0, 40.0 + GAP_MIN_DOOR_BUDGET_SEC)
        self.assertEqual(p, "LOOP_RETURN")
        self.assertEqual(why, "macro_exhausted_no_gap_budget")

    def test_phase_sm_loop_return_conservative_fallback(self) -> None:
        from ros2_rviz.go2_vlm_explorer import (
            LOOP_RETURN_BUFFER_SEC,
            LOOP_RETURN_NOMINAL_SPEED_MPS,
            estimate_return_time_sec,
            step_explore_phase,
        )

        # When BFS is available, uses exact BFS distance
        t_bfs = estimate_return_time_sec((10.0, 0.0), (0.0, 0.0), bfs_dist_home_m=14.0, last_known_bfs_home_m=12.0)
        self.assertAlmostEqual(t_bfs, 14.0 / LOOP_RETURN_NOMINAL_SPEED_MPS + LOOP_RETURN_BUFFER_SEC, places=1)

        # When BFS fails (None), falls back to max(last_known_bfs, 2.0 * euclid)
        t_euclid = estimate_return_time_sec((10.0, 0.0), (0.0, 0.0), bfs_dist_home_m=None, last_known_bfs_home_m=12.0)
        self.assertAlmostEqual(t_euclid, 20.0 / LOOP_RETURN_NOMINAL_SPEED_MPS + LOOP_RETURN_BUFFER_SEC, places=1)

        t_last = estimate_return_time_sec((5.0, 0.0), (0.0, 0.0), bfs_dist_home_m=None, last_known_bfs_home_m=18.0)
        self.assertAlmostEqual(t_last, 18.0 / LOOP_RETURN_NOMINAL_SPEED_MPS + LOOP_RETURN_BUFFER_SEC, places=1)

        # Trigger LOOP_RETURN once rem_time <= est_return_sec
        p, why = step_explore_phase(
            "GAP_EXPLOIT",
            elapsed_sec=530.0,
            max_duration_sec=600.0,
            est_return_sec=t_last,
            no_frontier_sec=0.0,
            since_new_target_sec=0.0,
            queued_doors_count=2,
            has_active_door=True,
        )
        self.assertEqual((p, why), ("LOOP_RETURN", "return_margin_reached"))

    def test_queue_normal_aware_dedup_and_requeue_after_closed_reopen(self) -> None:
        from ros2_rviz.go2_vlm_explorer import DeferredDoorQueue

        q = DeferredDoorQueue()
        e1, ev1 = q.enqueue((2.0, 0.0), (3.5, 0.0), (1.0, 0.0), 0.0, door_id=10, dist_m=3.5)
        self.assertIsNotNone(ev1)
        # Same door within 1.4m & normal within 45 deg -> merged (not duplicated), keeps closer obs
        e1_dup, ev_dup = q.enqueue((2.2, 0.1), (3.7, 0.1), (1.2, 0.1), 0.15, door_id=10, dist_m=1.4)
        self.assertIsNone(ev_dup)
        self.assertEqual(e1_dup["queue_id"], e1["queue_id"])
        self.assertAlmostEqual(e1_dup["dist_m"], 1.4, places=2)
        self.assertEqual(q.pending_count(), 1)

        # Opposite/perpendicular door within 1.4m (normal differs by 90 deg > 45 deg) -> kept SEPARATE!
        e2, ev2 = q.enqueue((2.4, 0.4), (2.4, 1.9), (2.4, -0.6), math.pi / 2.0, door_id=11, dist_m=2.0)
        self.assertIsNotNone(ev2)
        self.assertNotEqual(e2["queue_id"], e1["queue_id"])
        self.assertEqual(q.pending_count(), 2)

        # Mark e1 failed(reclassified_closed); later reopened observation IS allowed to re-queue!
        q.mark_failed(e1["queue_id"], "reclassified_closed")
        self.assertEqual(q.pending_count(), 1)
        e1_re, ev_re = q.enqueue((2.1, 0.0), (3.6, 0.0), (1.1, 0.0), 0.0, door_id=10, dist_m=1.3, reopened_now=True)
        self.assertIsNotNone(e1_re)
        self.assertIsNotNone(ev_re)
        self.assertTrue(ev_re.get("requeued_after_closed"))
        self.assertEqual(q.pending_count(), 2)

        # Mark e2 failed(lidar_blocked); NOT re-queued even if seen again
        q.mark_failed(e2["queue_id"], "lidar_blocked")
        e2_re, ev2_re = q.enqueue((2.4, 0.4), (2.4, 1.9), (2.4, -0.6), math.pi / 2.0, door_id=11, dist_m=1.2, reopened_now=True)
        self.assertIsNone(e2_re)
        self.assertIsNone(ev2_re)

    def test_queue_dynamic_bfs_reordering_and_per_door_cap(self) -> None:
        from ros2_rviz.go2_vlm_explorer import (
            DeferredDoorQueue,
            GAP_PER_DOOR_MAX_SEC,
            compute_grid_bfs_path_length,
            effective_per_door_cap_sec,
        )

        # Build a 40x40 open grid (0.2m res -> 8m x 8m) with a wall separating robot from Door A (detour) vs Door B (direct)
        w, h, res = 40, 40, 0.2
        grid = np.zeros((h, w), dtype=np.int16)
        # Vertical wall at x=4.0m (col 20) from y=0..6.8m (rows 0..34) forcing long detour around top to reach (5.0, 1.0)
        grid[0:34, 20] = 100
        g_list = grid.ravel().tolist()

        cost_fn = lambda s, g: compute_grid_bfs_path_length(g_list, w, h, res, (0.0, 0.0), s, g, obstacle_clearance_m=0.2)
        d_a = cost_fn((3.0, 1.0), (5.0, 1.0))  # Euclidean 2.0m, but BFS detour around wall is ~13m!
        d_b = cost_fn((3.0, 1.0), (1.0, 4.0))  # Euclidean 3.6m, direct BFS ~4.0m!
        self.assertIsNotNone(d_a)
        self.assertIsNotNone(d_b)
        self.assertGreater(d_a, d_b + 4.0)

        q = DeferredDoorQueue()
        e_a, _ = q.enqueue((5.2, 1.0), (6.5, 1.0), (5.0, 1.0), 0.0, door_id=1)
        e_b, _ = q.enqueue((0.8, 4.0), (0.2, 4.0), (1.0, 4.0), math.pi, door_id=2)

        # From (3.0, 1.0), dynamic BFS MUST pop Door B first (shorter actual path despite larger Euclidean dist!)
        pop1, _ = q.pop_next((3.0, 1.0), now_mono=100.0, path_cost_fn=cost_fn)
        self.assertEqual(pop1["queue_id"], e_b["queue_id"])
        q.mark_entered(pop1["queue_id"])

        # After moving to (5.0, 2.0), Door A is now right next to robot and pops next
        pop2, _ = q.pop_next((5.0, 2.0), now_mono=120.0, path_cost_fn=cost_fn)
        self.assertEqual(pop2["queue_id"], e_a["queue_id"])

        # Per-door cap obeys min(GAP_PER_DOOR_MAX_SEC, rem_time - est_return_sec)
        self.assertAlmostEqual(effective_per_door_cap_sec(200.0, 40.0), GAP_PER_DOOR_MAX_SEC, places=2)
        self.assertAlmostEqual(effective_per_door_cap_sec(65.0, 40.0), 25.0, places=2)
        self.assertAlmostEqual(effective_per_door_cap_sec(30.0, 40.0), 0.0, places=2)

    def test_queue_revalidate_on_pop_and_retry_limit(self) -> None:
        from ros2_rviz.go2_vlm_explorer import DeferredDoorQueue, MAX_DOOR_RETRIES_COUNT

        q = DeferredDoorQueue()
        e_closed, _ = q.enqueue((1.0, 0.0), (2.5, 0.0), (0.2, 0.0), 0.0, door_id=21)
        e_open, _ = q.enqueue((5.0, 0.0), (6.5, 0.0), (4.2, 0.0), 0.0, door_id=22)

        # On pop, door 21 is no longer in known_open_ids -> skipped as failed(reclassified_closed), door 22 popped!
        popped, evs = q.pop_next((0.0, 0.0), now_mono=10.0, known_open_ids={22})
        self.assertEqual(popped["queue_id"], e_open["queue_id"])
        failed_evs = [e for e in evs if e["stage"] == "failed"]
        self.assertEqual(len(failed_evs), 1)
        self.assertEqual(failed_evs[0]["queue_id"], e_closed["queue_id"])
        self.assertEqual(failed_evs[0]["fail_reason"], "reclassified_closed")

        # Retry limit MAX_DOOR_RETRIES_COUNT = 2
        term1, ev_r1 = q.record_attempt_failure(e_open["queue_id"], "timeout_stall", now_mono=20.0, retry_cooldown_sec=5.0)
        self.assertFalse(term1)
        self.assertEqual(ev_r1["stage"], "retry_queued")
        term2, ev_r2 = q.record_attempt_failure(e_open["queue_id"], "timeout_stall", now_mono=30.0, retry_cooldown_sec=5.0)
        self.assertTrue(term2)
        self.assertEqual(ev_r2["stage"], "failed")
        self.assertEqual(e_open["attempts"], MAX_DOOR_RETRIES_COUNT)

    def test_legacy_strategy_parity_keeps_fixes_without_deferral(self) -> None:
        from ros2_rviz.go2_vlm_explorer import (
            FurnitureGuardState,
            build_arg_parser,
            pick_unvisited_open_door,
        )
        from vlm.sensor_context import resolve_door_open_state

        # Default CLI strategy is now unified two_phase, while explicit --explore-strategy legacy keeps legacy parity
        args_default = build_arg_parser().parse_args([])
        self.assertEqual(args_default.explore_strategy, "two_phase")
        args = build_arg_parser().parse_args(["--explore-strategy", "legacy"])
        self.assertEqual(args.explore_strategy, "legacy")

        # Legacy still immediately selects an unvisited open door without deferring
        door_scene = {
            "timestamp": 1700000000.0,
            "known_open_doors": [{"id": 3, "position_xy": [2.2, 0.0], "approach_xy": [1.0, 0.0], "state": "open"}],
        }
        cand = pick_unvisited_open_door(door_scene, (0.0, 0.0, 0.0), entered_door_xys=[])
        self.assertIsNotNone(cand)
        self.assertEqual(cand["door_id"], 3)

        # Commits 1 & 2 fixes remain active in legacy mode:
        self.assertEqual(resolve_door_open_state("door", "closed", 0.5, 1.4, [5.0] * 180, -math.pi / 2, math.pi / 180), "closed")
        fg = FurnitureGuardState()
        self.assertFalse(fg.update(True, narrow_front_m=1.2, front_m=1.0, floor_area_frac=0.10))
        self.assertTrue(fg.update(True, narrow_front_m=1.2, front_m=1.0, floor_area_frac=0.10))

    def test_safety_shields_parametrized_across_both_phases(self) -> None:
        from ros2_rviz.go2_vlm_explorer import compute_slow_vlm_explore_cmd

        now_u = 1700000000.0
        clear_sec = {"front": 3.0, "front_left": 2.5, "left": 2.0, "rear": 2.0, "right": 2.0, "front_right": 2.5}
        bumper_gap = {"valid_scan": True, "narrow_front_m": 0.42, "front_bumper_blocked": True, "rear_clear": True, "gap_found": True, "gap_width_m": 0.85}
        closed_glass_scene = {
            "timestamp": now_u,
            "cognitive_action": "CONTINUE_AUTONOMOUS",
            "projected_objects": [{"label": "glass_door", "state": "closed", "x_norm": 0.50, "dist_m": 1.3}],
            "hazards": [],
        }

        for phase, door_bearing in (("MACRO_EXPLORE", None), ("GAP_EXPLOIT", 0.05)):
            with self.subTest(phase=phase):
                # 1. Tilt shield
                vx, vyaw, why = compute_slow_vlm_explore_cmd(
                    clear_sec, 16.0, None, 0.0, now_unix=now_u, open_door_bearing_rad=door_bearing
                )
                self.assertEqual((vx, vyaw, why), (0.0, 0.0, "SAFE_STOP_TILT"))

                # 2. Chin-bumper shield
                vx_b, _, why_b = compute_slow_vlm_explore_cmd(
                    clear_sec, 1.0, None, 0.0, now_unix=now_u, open_door_bearing_rad=door_bearing, doorway_gap=bumper_gap
                )
                self.assertLessEqual(vx_b, 0.0)
                self.assertIn(why_b, ("LIDAR_BACKUP", "LIDAR_AVOID_TURN", "CORRIDOR_UTURN"))

                # 3. Closed/glass door shield
                vx_g, _, why_g = compute_slow_vlm_explore_cmd(
                    clear_sec, 1.0, closed_glass_scene, 0.0, now_unix=now_u, open_door_bearing_rad=door_bearing
                )
                self.assertEqual((vx_g, why_g), (0.0, "VLM_CLOSED_DOOR_TURN"))

    def test_finalize_logs_derives_deferred_doors_and_unreachable_fraction(self) -> None:
        from scripts.finalize_run_logs import compute_run_metrics

        explorer_rows = [
            {"timestamp_unix": 100.0, "reason": "FRONTIER_WALK_TURN"},
            {"timestamp_unix": 101.0, "event_type": "door_lifecycle", "stage": "queued", "queue_id": 1, "reachable_at_queue": True},
            {"timestamp_unix": 102.0, "event_type": "door_lifecycle", "stage": "queued", "queue_id": 2, "reachable_at_queue": True},
            {"timestamp_unix": 103.0, "event_type": "door_lifecycle", "stage": "queued", "queue_id": 3, "reachable_at_queue": False},
            {"timestamp_unix": 104.0, "event_type": "door_lifecycle", "stage": "queued", "queue_id": 4, "reachable_at_queue": False},
            {"timestamp_unix": 110.0, "event_type": "phase_transition", "from_phase": "MACRO_EXPLORE", "to_phase": "GAP_EXPLOIT", "transition_reason": "macro_frontiers_exhausted", "queued_doors": 4, "elapsed_sec": 10.0},
            {"timestamp_unix": 111.0, "event_type": "door_lifecycle", "stage": "popped", "queue_id": 1, "reachable_at_queue": True},
            {"timestamp_unix": 115.0, "event_type": "door_lifecycle", "stage": "entered", "queue_id": 1, "reachable_at_queue": True},
            {"timestamp_unix": 116.0, "event_type": "door_lifecycle", "stage": "failed", "queue_id": 2, "reachable_at_queue": True, "fail_reason": "reclassified_closed"},
        ]
        summary = compute_run_metrics([], [], explorer_rows, map_name="test_two_phase")
        dd = summary["explorer"]["deferred_doors"]
        self.assertEqual(summary["explorer"]["state_counts"], {"FRONTIER_WALK_TURN": 1})
        self.assertEqual(len(summary["explorer"]["phase_transitions"]), 1)
        self.assertEqual(dd["queued_total"], 4)
        self.assertEqual(dd["reachable_at_queue"], 2)
        self.assertEqual(dd["unreachable_at_queue"], 2)
        self.assertAlmostEqual(dd["unreachable_fraction"], 0.5, places=3)
        self.assertTrue(dd["unreachable_flagged"])  # 50% > 30% flag threshold!
        self.assertEqual(dd["entered"], 1)
        self.assertEqual(dd["entered_reachable"], 1)
        self.assertAlmostEqual(dd["reachable_entry_rate"], 0.5, places=3)
        self.assertEqual(dd["failed"], 1)
        self.assertEqual(dd["failed_reasons"], {"reclassified_closed": 1})
        self.assertEqual(dd["remaining_queued"], 2)

    def test_corridor_door_replay_fixture_20261211(self) -> None:
        from ros2_rviz.go2_vlm_explorer import (
            DoorCommitTracker,
            FurnitureGuardState,
            compute_slow_vlm_explore_cmd,
        )
        from vlm.sensor_context import detect_glass_suspect_door, resolve_door_open_state

        fixture_path = REPO_ROOT / "tests" / "fixtures" / "corridor_door_replay_20261211.json"
        self.assertTrue(fixture_path.exists())
        self.assertLess(fixture_path.stat().st_size, 5120)  # Committed fixture strictly < 5 KB
        data = json.loads(fixture_path.read_text(encoding="utf-8"))

        # Replay Bug 1: VLM door(closed) with deep LiDAR between jambs MUST stay closed (zero false-opens!)
        ang_min = -math.pi / 2.0
        ang_inc = math.radians(1.0)
        for case in data["bug1_closed_door_cases"]:
            ranges = []
            for i in range(181):
                a = ang_min + i * ang_inc
                ranges.append(case["center_depth_m"] if abs(a) <= math.radians(8.0) else case["jamb_dist_m"])
            st = resolve_door_open_state("door", case["vlm_state"], case["x_norm"], case["approx_dist_m"], ranges, ang_min, ang_inc)
            gs = detect_glass_suspect_door(case["vlm_state"], case["x_norm"], case["approx_dist_m"], ranges, ang_min, ang_inc)
            self.assertEqual(st, case["expected_state"], msg=case["case_id"])
            self.assertEqual(gs, case["expected_glass_suspect"], msg=case["case_id"])

        # Replay Bug 2: Open doorway threshold frames MUST NOT stall on AWAIT_VLM or false VLM_FURNITURE_AVOID_TURN!
        tracker = DoorCommitTracker()
        fg = FurnitureGuardState()
        crossed = False
        now_u = 1700000000.0
        for idx, fr in enumerate(data["bug2_doorway_threshold_frames"]):
            t_mono = 100.0 + float(fr["t_offset_s"])
            if idx == 0:
                tracker.start(tuple(fr["door_xy"]), float(fr["door_normal_yaw"]), tuple(fr["robot_xy"]), now_mono=t_mono)
            committed, outcome, s_along = tracker.update(tuple(fr["robot_xy"]), now_mono=t_mono, front_m=float(fr["front_m"]))
            if outcome == "crossed":
                crossed = True
            furn_blk = fg.update(
                bool(fr["vlm_furniture_blocking"]),
                float(fr["narrow_front_m"]),
                float(fr["front_m"]),
                float(fr["floor_area_frac"]),
            )
            self.assertFalse(furn_blk, msg=f"frame {idx} should NOT trigger furniture block on clear doorway")
            scene = {
                "timestamp": now_u,
                "cognitive_action": "CONTINUE_AUTONOMOUS",
                "floor_path": {"polygon_area_fraction": float(fr["floor_area_frac"]), "polygon_center_uv": [0.50, 0.72]},
                "projected_objects": (
                    [{"label": "chair", "state": "none", "x_norm": 0.50, "dist_m": 1.0, "bbox_1000": [320, 420, 680, 860]}]
                    if fr["vlm_furniture_blocking"]
                    else []
                ),
                "hazards": [],
            }
            gap = {
                "valid_scan": True,
                "narrow_front_m": float(fr["narrow_front_m"]),
                "front_bumper_blocked": False,
                "rear_clear": True,
                "gap_found": bool(fr["gap_found"]),
                "gap_width_m": float(fr["gap_width_m"]),
                "gap_bearing_rad": float(fr["open_door_bearing_rad"]),
            }
            sec = {"front": float(fr["front_m"]), "front_left": 1.3, "front_right": 1.3, "left": 1.2, "right": 1.2, "rear": 2.0}
            vx, _, why = compute_slow_vlm_explore_cmd(
                sec,
                1.0,
                scene,
                0.0,
                awaiting_vlm=(not committed),  # AWAIT_VLM deferred while committed!
                now_unix=now_u,
                open_door_bearing_rad=float(fr["open_door_bearing_rad"]),
                doorway_gap=gap,
                furniture_blocked_override=furn_blk,
                commit_past_threshold=(committed and s_along > 0.0),
            )
            if committed:
                self.assertGreater(vx, 0.20, msg=f"frame {idx} stalled ({why})")
                self.assertNotIn(why, ("AWAIT_VLM", "VLM_FURNITURE_AVOID_TURN"))
        self.assertTrue(crossed)

    def test_doorway_threshold_gap_flicker_does_not_trigger_corridor_uturn(self) -> None:
        """Regression test for live frame 1797008960.737: front=0.673 (jambs at +-30 deg), narrow_front=4.129m
        (wide-open room straight ahead), gap_found=False for 1 tick -> MUST continue OPEN_DOOR_SQUEEZE, never CORRIDOR_UTURN!"""
        from ros2_rviz.go2_vlm_explorer import compute_slow_vlm_explore_cmd

        now_u = 1797008960.737
        jamb_sectors = {"front": 0.673, "front_left": 0.72, "front_right": 0.74, "left": 0.90, "right": 0.90, "rear": 2.5}
        flicker_gap = {
            "valid_scan": True,
            "narrow_front_m": 4.129,
            "front_bumper_blocked": False,
            "rear_clear": True,
            "gap_found": False,
            "gap_width_m": 0.0,
            "gap_bearing_rad": 0.0,
            "gap_center_front_m": 4.129,
        }
        vx, _, why = compute_slow_vlm_explore_cmd(
            jamb_sectors, 1.0, None, 0.0, now_unix=now_u, open_door_bearing_rad=0.04, doorway_gap=flicker_gap
        )
        self.assertEqual(why, "OPEN_DOOR_SQUEEZE")
        self.assertGreater(vx, 0.20)

        # Even without an active open_door_bearing_rad, narrow_front=4.13m MUST NOT trigger CORRIDOR_UTURN!
        _, _, why_no_door = compute_slow_vlm_explore_cmd(
            jamb_sectors, 1.0, None, 0.0, now_unix=now_u, open_door_bearing_rad=None, doorway_gap=flicker_gap
        )
        self.assertNotEqual(why_no_door, "CORRIDOR_UTURN")

        # Hard chin bumper MUST STILL preempt even when narrow_front is deep!
        bumper_gap = dict(flicker_gap, front_bumper_blocked=True)
        vx_b, _, why_b = compute_slow_vlm_explore_cmd(
            jamb_sectors, 1.0, None, 0.0, now_unix=now_u, open_door_bearing_rad=0.04, doorway_gap=bumper_gap
        )
        self.assertLessEqual(vx_b, 0.0)
        self.assertEqual(why_b, "LIDAR_BACKUP")


class Section10AcceptanceTests(unittest.TestCase):
    """All 15 acceptance tests for Phase A (Dijkstra utility, semantic pockets, blacklist)
    and Phase B (LidarOpeningTracker, 2-view DOOR_VERIFY, scan-to-map health, virtual walls, ExcursionLeash)."""

    def test_acc_01_frontier_behind_sealed_wall_returns_none(self) -> None:
        from ros2_rviz.go2_vlm_explorer import find_best_frontier_bearing

        w, h, res = 80, 80, 0.1
        grid = np.full((h, w), -1, dtype=np.int16)
        grid[20:40, 20:60] = 0     # Explored room around robot at (0, 0)
        grid[19, 19:61] = 100      # Solid outer perimeter walls
        grid[40, 19:61] = 100
        grid[19:41, 19] = 100
        grid[19:41, 60] = 100
        # Stray unknown cells ONLY outside the sealed wall -> unreachable!
        self.assertIsNone(find_best_frontier_bearing(grid.ravel().tolist(), w, h, res, (-4.0, -3.0), (0.0, 0.0, 0.0)))

    def test_acc_02_enclosed_table_speckles_masked_open_corridor_kept(self) -> None:
        from ros2_rviz.go2_vlm_explorer import find_best_frontier_bearing
        from vlm.semantic_map import fuse_lidar_vlm_occupancy_grid

        w, h, res = 100, 100, 0.1
        grid = np.zeros((h, w), dtype=np.int16)
        # Put a real unexplored corridor on the +X side (x > +2.5m)
        grid[:, 75:100] = -1
        # Put a tiny 2x2 unknown speckle just outside the 0.48m table disc at (-1.8, 0.0) surrounded by walls/table
        grid[49:51, 25:27] = -1
        grid[47:53, 24] = 100
        grid[48, 24:29] = 100
        grid[51, 24:29] = 100
        lms = [{"label": "table", "category": "furniture", "position_xy": [-1.8, 0.0], "state": ""}]
        fused, stats = fuse_lidar_vlm_occupancy_grid(grid.ravel().tolist(), w, h, res, (-5.0, -5.0), lms, [])
        self.assertGreaterEqual(stats["semantic_pockets_masked"], 1)
        # Large +X corridor remains completely unmasked and is selected!
        pick = find_best_frontier_bearing(fused, w, h, res, (-5.0, -5.0), (0.0, 0.0, 0.0))
        self.assertIsNotNone(pick)
        self.assertGreater(pick[0], 2.0)

    def test_acc_03_near_bfs_frontier_beats_far_across_u_wall(self) -> None:
        from ros2_rviz.go2_vlm_explorer import find_best_frontier_bearing

        # 80x80 grid (0.2m res -> 16m x 16m), robot at (4.0, 4.0)
        w, h, res = 80, 80, 0.2
        grid = np.zeros((h, w), dtype=np.int16)
        # U-wall blocking direct path to (7.0, 4.0), forcing 16m+ detour around y=12m
        grid[5:60, 28] = 100
        grid[55:75, 45:75] = -1  # Far unknown behind U-wall
        grid[30:45, 5:12] = -1   # Near local unknown at x ~ 2.4m (4m direct!)
        pick = find_best_frontier_bearing(grid.ravel().tolist(), w, h, res, (0.0, 0.0), (4.0, 4.0, math.pi))
        self.assertIsNotNone(pick)
        self.assertLess(pick[0], 3.5)

    def test_acc_04_dijkstra_revisit_cost_prefers_clean_path(self) -> None:
        from ros2_rviz.go2_vlm_explorer import find_best_frontier_bearing

        w, h, res = 80, 80, 0.2
        grid = np.zeros((h, w), dtype=np.int16)
        # Equal-distance frontiers at x=-4m (heavily visited corridor) vs x=+4m (clean corridor)
        grid[30:50, 0:15] = -1
        grid[30:50, 65:80] = -1
        # Heavy visits on the -X side between robot (8.0, 8.0) and x=3.0m
        vb = {(bx, 8): 15 for bx in range(3, 8)}
        pick = find_best_frontier_bearing(grid.ravel().tolist(), w, h, res, (0.0, 0.0), (8.0, 8.0, 0.0), visited_bins=vb)
        self.assertIsNotNone(pick)
        self.assertGreater(pick[0], 10.0)  # Chooses the clean +X side!

    def test_acc_05_strict_blacklist_ladder_and_300s_cap(self) -> None:
        from ros2_rviz.go2_vlm_explorer import (
            FRONTIER_BLACKLIST_MAX_SEC,
            FrontierBlacklist,
            find_best_frontier_bearing,
        )

        bl = FrontierBlacklist()
        fc1 = bl.record_failure((3.0, 0.0), now_mono=10.0)
        self.assertEqual(fc1, 1)
        self.assertTrue(bl.is_blocked((3.0, 0.0), now_mono=35.0))
        self.assertFalse(bl.is_blocked((3.0, 0.0), now_mono=45.0))

        fc2 = bl.record_failure((3.0, 0.0), now_mono=50.0)
        self.assertEqual(fc2, 2)
        self.assertTrue(bl.is_blocked((3.0, 0.0), now_mono=130.0))

        fc3 = bl.record_failure((3.0, 0.0), now_mono=140.0, patch_occ_frac=0.10)
        self.assertEqual(fc3, 3)
        # Capped at FRONTIER_BLACKLIST_MAX_SEC (300s) even if map never changes
        self.assertTrue(bl.is_blocked((3.0, 0.0), now_mono=400.0))
        self.assertFalse(bl.is_blocked((3.0, 0.0), now_mono=140.0 + FRONTIER_BLACKLIST_MAX_SEC + 1.0))

        # Strict exclusion in find_best_frontier_bearing: if the only frontier is blacklisted, returns None!
        w, h, res = 60, 60, 0.1
        grid = np.zeros((h, w), dtype=np.int16)
        grid[20:40, 50:60] = -1
        bl_only = FrontierBlacklist()
        bl_only.record_failure((2.0, 0.0), now_mono=100.0)
        self.assertIsNone(
            find_best_frontier_bearing(grid.ravel().tolist(), w, h, res, (-3.0, -3.0), (0.0, 0.0, 0.0), blacklist=bl_only, now_mono=105.0)
        )

    def test_acc_06_hysteresis_no_switch_under_30pct_gain(self) -> None:
        from ros2_rviz.go2_vlm_explorer import find_best_frontier_bearing

        w, h, res = 80, 80, 0.2
        grid = np.zeros((h, w), dtype=np.int16)
        # Two nearly symmetric frontiers (~10% difference) at +X and -X; robot at (8.0, 8.0)
        grid[30:48, 0:15] = -1
        grid[30:50, 65:80] = -1
        # Robot facing +Y (pi/2) so +X and -X are symmetric in bearing -> <30% gain diff keeps -X goal!
        pick = find_best_frontier_bearing(
            grid.ravel().tolist(), w, h, res, (0.0, 0.0), (8.0, 8.0, math.pi / 2.0),
            current_goal_xy=(3.0, 7.8), hysteresis_ratio=1.30,
        )
        self.assertIsNotNone(pick)
        self.assertLess(pick[0], 5.0)

    def test_acc_07_narrow_gap_below_robot_width_rejected(self) -> None:
        from ros2_rviz.go2_vlm_explorer import GO2_MIN_DOOR_WIDTH_M, analyze_doorway_gap_from_scan

        ang_min, ang_inc = -math.pi / 2.0, math.radians(1.0)
        # 0.21m narrow gap in wall at 1.1m (< 1.40m open_depth_m; too narrow for Go2's 0.52m minimum doorway width)
        ranges = [4.0 if abs(ang_min + i * ang_inc) <= math.radians(5.0) else 1.1 for i in range(181)]
        gap = analyze_doorway_gap_from_scan(ranges, ang_min, ang_inc, target_bearing_rad=0.0)
        self.assertFalse(gap["gap_found"])
        self.assertLess(gap["gap_width_m"], GO2_MIN_DOOR_WIDTH_M)

    def test_acc_08_glass_door_becomes_virtual_wall_never_crossed(self) -> None:
        from ros2_rviz.go2_vlm_explorer import DoorJobManager, find_best_frontier_bearing
        from vlm.semantic_map import fuse_lidar_vlm_occupancy_grid

        mgr = DoorJobManager()
        job, _ = mgr.upsert_candidate((2.0, 0.0), 0.0, 1.0)
        job_upd, ev = mgr.apply_vlm_fusion(job["job_id"], lidar_clear=True, vlm_state="closed", material="glass")
        self.assertEqual(ev, "GLASS_CLOSED")
        self.assertTrue(job_upd["virtual_wall_active"])

        # Virtual wall stamps into /go2/fused_map, blocking frontier behind the glass door!
        w, h, res = 80, 80, 0.1
        grid = np.zeros((h, w), dtype=np.int16)
        grid[:, 65:80] = -1       # Unknown behind glass at x > +2.5m
        grid[0:36, 59:61] = 100   # Wall above doorway
        grid[45:80, 59:61] = 100  # Wall below doorway (leaving 0.9m gap at x=+2.0m, y=0.0m)
        fused, stats = fuse_lidar_vlm_occupancy_grid(
            grid.ravel().tolist(), w, h, res, (-4.0, -4.0), [], [], virtual_walls=mgr.active_virtual_walls()
        )
        self.assertGreaterEqual(stats["virtual_walls_stamped"], 1)
        self.assertIsNone(find_best_frontier_bearing(fused, w, h, res, (-4.0, -4.0), (0.0, 0.0, 0.0)))

    def test_acc_09_vlm_unavailable_defers_door_crossing(self) -> None:
        from ros2_rviz.go2_vlm_explorer import DoorJobManager

        job = {"job_id": 1, "material": "solid", "crossed_before": True, "glass_suspect": False}
        decision, reason = DoorJobManager.evaluate_door_verify_gate(
            job, [], loc_healthy=True, scan_consistency=0.90, local_lidar_clear=True,
            forward_room_depth_m=3.0, vlm_available=False,
        )
        self.assertEqual(decision, "DEFER_VLM_UNAVAILABLE")
        self.assertEqual(reason, "vlm_unavailable")

    def test_acc_10_excursion_budget_hit_and_battery_triggers_return(self) -> None:
        from ros2_rviz.go2_vlm_explorer import ExcursionLeash

        leash = ExcursionLeash((0.0, 0.0), start_mono=100.0, max_path_m=15.0, max_sec=120.0, min_battery_soc_pct=20.0)
        leash.update_pose((0.0, 0.0))
        leash.update_pose((8.0, 0.0))
        self.assertIsNone(leash.check_budget(110.0, rem_global_sec=200.0, est_return_sec=30.0, battery_soc_pct=60.0))
        # Path distance >= 15m triggers return
        leash.update_pose((16.0, 0.0))
        self.assertEqual(leash.check_budget(115.0, rem_global_sec=200.0, est_return_sec=30.0, battery_soc_pct=60.0), "path_distance")
        # Low BMS battery SOC <= 20% triggers return
        leash2 = ExcursionLeash((0.0, 0.0), start_mono=100.0)
        self.assertEqual(leash2.check_budget(110.0, rem_global_sec=200.0, est_return_sec=30.0, battery_soc_pct=19.0), "battery_low")

    def test_acc_11_lidar_opening_tracker_clean_depth_mismatch_and_turning(self) -> None:
        from ros2_rviz.go2_vlm_explorer import LidarOpeningTracker

        ang_min, ang_inc = -math.pi / 2.0, math.radians(1.0)
        tracker = LidarOpeningTracker(consec_scans=4)

        # Case 1: Clean 0.9m doorway on same wall line (2.0m jambs, 5.0m deep gap) -> confirmed after 4 scans
        clean_scan = [5.0 if abs(ang_min + i * ang_inc) <= math.radians(12.0) else 2.0 for i in range(181)]
        for k in range(4):
            conf = tracker.process_scan(clean_scan, ang_min, ang_inc, (0.0, 0.0, 0.0), vx=0.25, vyaw=0.05)
        self.assertEqual(len(conf), 1)
        self.assertGreaterEqual(conf[0]["width_m"], 0.60)

        # Case 2: Two unrelated objects at different depths (left=1.2m, right=3.8m) -> REJECTED!
        tracker2 = LidarOpeningTracker(consec_scans=1)
        mismatch_scan = []
        for i in range(181):
            a = ang_min + i * ang_inc
            if abs(a) <= math.radians(12.0):
                mismatch_scan.append(6.0)
            elif a < 0:
                mismatch_scan.append(1.2)
            else:
                mismatch_scan.append(3.8)
        self.assertEqual(tracker2.process_scan(mismatch_scan, ang_min, ang_inc, (0.0, 0.0, 0.0), vx=0.1, vyaw=0.0), [])

        # Case 3: Gap seen while turning rapidly (vyaw=0.65 > 0.35) -> ignored during spin, confirmed with allow_turning/low vyaw
        self.assertEqual(tracker2.process_scan(clean_scan, ang_min, ang_inc, (0.0, 0.0, 0.0), vx=0.0, vyaw=0.65), [])
        self.assertEqual(len(tracker2.process_scan(clean_scan, ang_min, ang_inc, (0.0, 0.0, 0.0), vx=0.0, vyaw=0.65, allow_turning=True)), 1)

    def test_acc_12_glass_suspect_door_requires_two_vlm_views(self) -> None:
        from ros2_rviz.go2_vlm_explorer import DoorJobManager

        job = {"job_id": 2, "material": "glass", "crossed_before": True, "glass_suspect": True}
        one_view = [{"state": "open", "material": "glass", "confidence": 0.95, "hazard": False}]
        dec1, _ = DoorJobManager.evaluate_door_verify_gate(
            job, one_view, loc_healthy=True, scan_consistency=0.85, local_lidar_clear=True, forward_room_depth_m=3.5
        )
        self.assertEqual(dec1, "NEED_ANOTHER_VIEW")

        two_views = one_view + [{"state": "open", "material": "glass", "confidence": 0.92, "hazard": False}]
        dec2, _ = DoorJobManager.evaluate_door_verify_gate(
            job, two_views, loc_healthy=True, scan_consistency=0.85, local_lidar_clear=True, forward_room_depth_m=3.5
        )
        self.assertEqual(dec2, "PASS")

    def test_acc_13_07m_door_crossable_via_local_lidar_even_if_inflated_grid_closes_it(self) -> None:
        from ros2_rviz.go2_vlm_explorer import DoorJobManager, GO2_MIN_DOOR_WIDTH_M, analyze_doorway_gap_from_scan

        # Global 0.1m grid inflated by 0.28m closes a 0.70m doorway, but live local LiDAR sees 0.70m >= 0.52m!
        ang_min, ang_inc = -math.pi / 2.0, math.radians(1.0)
        ranges = [4.0 if abs(ang_min + i * ang_inc) <= math.radians(13.0) else 1.5 for i in range(181)]
        gap = analyze_doorway_gap_from_scan(ranges, ang_min, ang_inc, target_bearing_rad=0.0)
        self.assertTrue(gap["gap_found"])
        self.assertGreaterEqual(gap["gap_width_m"], GO2_MIN_DOOR_WIDTH_M)

        job = {"job_id": 3, "material": "solid", "crossed_before": True, "glass_suspect": False}
        dec, _ = DoorJobManager.evaluate_door_verify_gate(
            job, [{"state": "open", "material": "solid", "confidence": 0.90, "hazard": False}],
            loc_healthy=True, scan_consistency=0.85, local_lidar_clear=bool(gap["gap_found"]),
            forward_room_depth_m=3.2,
        )
        self.assertEqual(dec, "PASS")

    def test_acc_14_virtual_wall_unstamped_only_after_fresh_vlm_and_lidar_confirm(self) -> None:
        from ros2_rviz.go2_vlm_explorer import DoorJobManager

        mgr = DoorJobManager()
        job, _ = mgr.upsert_candidate((1.0, 0.0), 0.0, 0.9)
        mgr.apply_vlm_fusion(job["job_id"], lidar_clear=True, vlm_state="closed", material="glass")
        self.assertTrue(job["virtual_wall_active"])

        # LiDAR alone or VLM alone MUST NOT unstamp!
        self.assertFalse(mgr.try_unstamp_virtual_wall(job["job_id"], fresh_vlm_open=False, lidar_clear=True))
        self.assertFalse(mgr.try_unstamp_virtual_wall(job["job_id"], fresh_vlm_open=True, lidar_clear=False))
        self.assertTrue(job["virtual_wall_active"])

        # Both fresh VLM open AND LiDAR clear unstamp cleanly
        self.assertTrue(mgr.try_unstamp_virtual_wall(job["job_id"], fresh_vlm_open=True, lidar_clear=True))
        self.assertFalse(job["virtual_wall_active"])
        self.assertEqual(mgr.active_virtual_walls(), [])

    def test_acc_15_localization_gate_refuses_crossing_when_scan_consistency_low(self) -> None:
        from ros2_rviz.go2_vlm_explorer import DoorJobManager, compute_scan_to_map_consistency

        w, h, res = 60, 60, 0.1
        grid = np.zeros((h, w), dtype=np.int16)
        grid[45, :] = 100  # Wall at y = +1.5m
        ang_min, ang_inc = -math.pi / 4.0, math.radians(5.0)
        # Endpoints at y = +1.5m -> high consistency; shifted endpoints at y = +0.5m -> low consistency (0.0)
        good_scan = [1.5 / max(0.2, math.sin(ang_min + i * ang_inc)) if (ang_min + i * ang_inc) > 0.2 else float("inf") for i in range(19)]
        drifted_scan = [0.5 for _ in range(19)]
        c_good = compute_scan_to_map_consistency(good_scan, ang_min, ang_inc, (0.0, 0.0, 0.0), grid.ravel().tolist(), w, h, res, (-3.0, -3.0))
        c_bad = compute_scan_to_map_consistency(drifted_scan, ang_min, ang_inc, (0.0, 0.0, 0.0), grid.ravel().tolist(), w, h, res, (-3.0, -3.0))
        self.assertGreater(c_good, 0.80)
        self.assertLess(c_bad, 0.20)

        job = {"job_id": 4, "material": "solid", "crossed_before": True, "glass_suspect": False}
        dec, reason = DoorJobManager.evaluate_door_verify_gate(
            job, [{"state": "open", "material": "solid", "confidence": 0.95, "hazard": False}],
            loc_healthy=True, scan_consistency=c_bad, local_lidar_clear=True, forward_room_depth_m=3.0,
        )
        self.assertEqual(dec, "HOLD_RELOCALIZE")
        self.assertEqual(reason, "low_scan_to_map_consistency")

    def test_acc_16_narrow_090m_corridor_on_005m_map_keeps_frontier(self) -> None:
        from ros2_rviz.go2_vlm_explorer import build_arg_parser, find_best_frontier_bearing

        # Verify default --loop-return-dist is 18.0m (full corridor, not half-corridor 10.0m)
        args = build_arg_parser().parse_args([])
        self.assertGreaterEqual(args.loop_return_dist, 18.0)

        # 0.90m wide corridor on 0.05m map (18 cells wide, 160x80 = 8m x 4m):
        # 0.18m frontier extraction clearance keeps >=0.50m frontier span instead of pinching it to None!
        w, h, res = 160, 80, 0.05
        grid = np.full((h, w), -1, dtype=np.int16)
        grid[31:49, 10:110] = 0    # 0.90m wide free corridor (y in [-0.45, +0.45])
        grid[30, 10:110] = 100     # bottom wall
        grid[49, 10:110] = 100     # top wall
        grid[30:50, 9] = 100       # back wall behind robot
        pick = find_best_frontier_bearing(grid.ravel().tolist(), w, h, res, (-1.0, -2.0), (0.0, 0.0, 0.0))
        self.assertIsNotNone(pick)
        self.assertGreater(pick[0], 3.5)

    def test_acc_17_lidar_opening_with_missing_map_queues_and_stages_for_verify(self) -> None:
        from ros2_rviz.go2_vlm_explorer import (
            DeferredDoorQueue,
            STAGING_DIST_SOLID_M,
            has_missing_map_beyond_door,
        )

        # 80x80 grid (0.1m res): free corridor on -X side (x < 0), wall at x=0 with 0.9m doorway at y=0,
        # and missing (-1) room space on +X side (x > +0.2m) -> unk_beyond >= 0.25!
        w, h, res = 80, 80, 0.1
        grid = np.full((h, w), -1, dtype=np.int16)
        grid[:, 0:39] = 0        # Mapped corridor on -X side
        grid[0:35, 39:41] = 100  # Wall below doorway
        grid[45:80, 39:41] = 100 # Wall above doorway
        grid[35:45, 39:41] = 0   # Open doorway at (0.0, 0.0)

        unk_pos_x = has_missing_map_beyond_door(grid.ravel().tolist(), w, h, res, (-4.0, -4.0), (0.0, 0.0), 0.0)
        unk_neg_x = has_missing_map_beyond_door(grid.ravel().tolist(), w, h, res, (-4.0, -4.0), (0.0, 0.0), math.pi)
        self.assertGreaterEqual(unk_pos_x, 0.90)  # Missing map into +X room!
        self.assertEqual(unk_neg_x, 0.0)          # Already-mapped -X corridor!

        q = DeferredDoorQueue()
        app_xy = (-STAGING_DIST_SOLID_M, 0.0)
        entry, ev = q.enqueue((0.0, 0.0), (1.55, 0.0), app_xy, 0.0, needs_vlm_verify=True)
        self.assertIsNotNone(ev)
        self.assertTrue(entry["needs_vlm_verify"])

    def test_far_lidar_bearing_prefers_unexplored_map_over_already_mapped_corridor(self) -> None:
        from ros2_rviz.go2_vlm_explorer import find_longest_clear_lidar_bearing

        # 200x200 grid @ 0.1m (origin (-10, -10)):
        # +X direction (0 deg) is an already-mapped 10m corridor covered by T1..T3;
        # +90 deg (+Y) is an unvisited 6m corridor penetrating into unknown (-1) map space!
        w, h, res = 200, 200, 0.1
        grid = np.full((h, w), -1, dtype=np.int16)
        grid[90:110, 90:195] = 0   # Already-mapped +X corridor (x in [-1, +9.5])
        grid[90:130, 90:110] = 0   # Short mapped entrance toward +Y (y in [-1, +3]), unknown (-1) beyond y > +3

        angles = np.linspace(-math.pi, math.pi, 360, endpoint=False)
        ranges = np.full(360, 1.0, dtype=np.float64)
        ranges[np.abs(angles) <= math.radians(18.0)] = 9.5                         # Longer, but already mapped!
        ranges[np.abs(angles - math.pi / 2.0) <= math.radians(18.0)] = 6.2         # Shorter, penetrates unknown!

        res_b = find_longest_clear_lidar_bearing(
            ranges.tolist(),
            float(angles[0]),
            float(angles[1] - angles[0]),
            robot_xy_yaw=(0.0, 0.0, 0.0),
            grid_data=grid.ravel().tolist(),
            width=w,
            height=h,
            resolution=res,
            origin_xy=(-10.0, -10.0),
            visited_targets=[(2.5, 0.0), (5.0, 0.0), (7.5, 0.0)],
            visit_counts={(2, 0): 5, (4, 0): 5, (6, 0): 5},
        )
        self.assertIsNotNone(res_b)
        self.assertAlmostEqual(res_b[0], math.pi / 2.0, delta=0.25)

    def test_unified_planning_grid_zero_finder_follower_mismatch_on_005m_map(self) -> None:
        from ros2_rviz.go2_vlm_explorer import (
            compute_grid_bfs_next_waypoint,
            find_best_frontier_bearing,
        )

        # Realistic 300x460 @ 0.05m map (15m x 23m) with 1.2m corridor + sparse wall speckles + unexplored far end
        w, h, res = 300, 460, 0.05
        grid = np.full((h, w), -1, dtype=np.int16)
        grid[30:380, 138:162] = 0    # 1.20m wide free corridor (24 cells wide)
        grid[30:380, 137] = 100      # Left wall
        grid[30:380, 162] = 100      # Right wall
        grid[29, 137:163] = 100      # Back wall
        # Inject realistic SLAM speckle cells inside corridor (would pinch old step=2, pad=3 BFS!)
        grid[140, 148] = 100
        grid[210, 152] = 100
        grid[290, 146] = 100

        glist = grid.ravel().tolist()
        for ry in (-6.0, -3.0, 0.0, 3.0):
            f_res = find_best_frontier_bearing(
                glist, w, h, res, (-7.5, -10.0), (0.0, ry, math.pi / 2.0), return_waypoint=True
            )
            self.assertIsNotNone(f_res)
            fx, fy, _, wp_dijk = f_res
            self.assertIsNotNone(wp_dijk)
            wp_bfs = compute_grid_bfs_next_waypoint(glist, w, h, res, (-7.5, -10.0), (0.0, ry), (fx, fy))
            self.assertIsNotNone(wp_bfs)

    def test_loop_return_closes_unconditionally_at_start_even_below_loop_return_dist(self) -> None:
        from ros2_rviz.go2_vlm_explorer import should_close_loop_return

        # Reproduces the Dec 12 16:45 bug where reach=5.63m (< 18m) returned to 0.46m from start_xy
        # and previously spun forever instead of closing the loop!
        self.assertTrue(should_close_loop_return(True, False, (5.77, 1.10), (6.15, 0.84)))
        self.assertFalse(should_close_loop_return(True, False, (2.00, 1.10), (6.15, 0.84)))
        self.assertFalse(should_close_loop_return(False, False, (6.15, 0.84), (6.15, 0.84)))
        self.assertFalse(should_close_loop_return(True, True, (6.15, 0.84), (6.15, 0.84)))

    def test_frontier_t_disc_outward_push_and_40m_max_dist(self) -> None:
        from ros2_rviz.go2_vlm_explorer import find_best_frontier_bearing

        # 300x60 grid @ 0.1m (30m long corridor, x in [0, 30]): robot at x=2.0m,
        # mapped to x=25.0m with unknown (-1) at x > 25.0m (23.0m away > old 18.0m cap!).
        w, h, res = 300, 60, 0.1
        grid = np.full((h, w), -1, dtype=np.int16)
        grid[20:40, 10:250] = 0
        grid[19, 10:250] = 100
        grid[40, 10:250] = 100
        grid[19:41, 9] = 100

        vt = [(float(x), 3.0) for x in range(2, 22, 2)]  # T1..T10 along visited corridor
        pick = find_best_frontier_bearing(
            grid.ravel().tolist(),
            w,
            h,
            res,
            (0.0, 0.0),
            (2.0, 3.0, 0.0),
            visited_targets=vt,
            return_waypoint=True,
        )
        self.assertIsNotNone(pick)
        fx, fy, _, wp = pick
        self.assertGreater(fx, 23.0)  # Reaches beyond old 18.0m cap to far corridor end!
        self.assertIsNotNone(wp)

    def test_door_verify_controller_two_views_fresh_vlm_no_deadlock_and_reject_closed(self) -> None:
        from ros2_rviz.go2_vlm_explorer import DoorVerifyController, extract_vlm_guidance

        door = {
            "queue_id": 1,
            "door_xy": (1.0, 0.0),
            "approach_xy": (0.1, 0.0),
            "target_xy": (2.55, 0.0),
            "door_normal_yaw": 0.0,
            "material": "unknown",
            "crossed_before": False,
            "glass_suspect": False,
        }
        open_gap = {"gap_found": True, "gap_width_m": 0.90, "narrow_front_m": 2.4, "front_bumper_blocked": False}
        now_u = 1700000000.0
        vlm_open = extract_vlm_guidance(
            {
                "timestamp": now_u,
                "projected_objects": [
                    {"label": "door", "state": "open", "material": "solid", "x_norm": 0.50, "dist_m": 1.1, "confidence": 0.93}
                ],
            },
            now_unix=now_u,
        )
        self.assertEqual(vlm_open["front_door_state"], "open")
        self.assertEqual(vlm_open["front_door_material"], "solid")

        ctrl = DoorVerifyController()
        # 1. Far from staging -> APPROACHING
        r0 = ctrl.step(door, (-2.0, 0.0, 0.0), 10.0, vlm_seq=5, vlm_guidance=vlm_open, doorway_gap=open_gap)
        self.assertEqual(r0["status"], "APPROACHING")
        # 2. At staging, misaligned -> ALIGNING
        r1 = ctrl.step(door, (0.1, 0.0, 1.2), 11.0, vlm_seq=5, vlm_guidance=vlm_open, doorway_gap=open_gap)
        self.assertEqual(r1["status"], "ALIGNING")
        # 3. Aligned -> REQUEST_VLM (await_seq_target=5)
        r2 = ctrl.step(door, (0.1, 0.0, 0.0), 12.0, vlm_seq=5, vlm_guidance=vlm_open, doorway_gap=open_gap)
        self.assertEqual(r2["status"], "REQUEST_VLM")
        # 4. Stale vlm_seq=5 -> WAITING_VLM (NEVER reads stale frame!)
        r3 = ctrl.step(door, (0.1, 0.0, 0.0), 12.5, vlm_seq=5, vlm_guidance=vlm_open, doorway_gap=open_gap)
        self.assertEqual(r3["status"], "WAITING_VLM")
        # 5. Fresh View 1 (vlm_seq=6) -> requires 2nd view on first crossing -> SHIFTING_VIEW_2
        r4 = ctrl.step(door, (0.1, 0.0, 0.0), 13.0, vlm_seq=6, vlm_guidance=vlm_open, doorway_gap=open_gap)
        self.assertEqual(r4["status"], "SHIFTING_VIEW_2")
        # 6. Shifted +12 deg -> REQUEST_VLM for View 2
        r5 = ctrl.step(door, (0.1, 0.0, math.radians(12.0)), 14.0, vlm_seq=6, vlm_guidance=vlm_open, doorway_gap=open_gap)
        self.assertEqual(r5["status"], "REQUEST_VLM")
        # 7. Fresh View 2 (vlm_seq=7) -> PASS!
        r6 = ctrl.step(door, (0.1, 0.0, math.radians(12.0)), 15.0, vlm_seq=7, vlm_guidance=vlm_open, doorway_gap=open_gap)
        self.assertEqual(r6["status"], "PASS")

        # Closed glass door on View 1 -> immediate REJECT + GLASS_CLOSED virtual wall!
        vlm_glass = extract_vlm_guidance(
            {
                "timestamp": now_u,
                "projected_objects": [
                    {"label": "glass_door", "state": "closed", "x_norm": 0.50, "dist_m": 1.1, "confidence": 0.91}
                ],
            },
            now_unix=now_u,
        )
        ctrl2 = DoorVerifyController()
        self.assertEqual(ctrl2.step(door, (0.1, 0.0, 0.0), 20.0, vlm_seq=10, vlm_guidance=vlm_open, doorway_gap=open_gap)["status"], "REQUEST_VLM")
        r_rej = ctrl2.step(door, (0.1, 0.0, 0.0), 21.0, vlm_seq=11, vlm_guidance=vlm_glass, doorway_gap=open_gap)
        self.assertEqual(r_rej["status"], "REJECT")
        self.assertTrue(r_rej["stamp_virtual_wall"])
        self.assertEqual(r_rej["virtual_wall_kind"], "GLASS_CLOSED")

    def test_3d_lidar_overhead_canopy_detects_tabletop_and_ignores_open_corridor(self) -> None:
        from ros2_rviz.go2_rviz_bridge import detect_overhead_canopy

        # 1. Open corridor with left/right side walls only (|y| >= 0.7m) -> NOT overhead blocked
        xs = np.linspace(0.2, 2.5, 40, dtype=np.float32)
        zs = np.linspace(-0.1, 1.2, 40, dtype=np.float32)
        left_wall = np.column_stack((xs, np.full_like(xs, 0.75), zs))
        right_wall = np.column_stack((xs, np.full_like(xs, -0.75), zs))
        res_open = detect_overhead_canopy(np.vstack((left_wall, right_wall)))
        self.assertFalse(res_open["overhead_blocked"])

        # 2. Solid vertical wall directly ahead at x=0.70m (dense returns at BOTH z in [-0.15, 0.08] and [0.14, 0.82])
        wy = np.linspace(-0.22, 0.22, 15, dtype=np.float32)
        wz = np.linspace(-0.12, 0.80, 15, dtype=np.float32)
        yy, zz = np.meshgrid(wy, wz)
        wall_pts = np.column_stack((np.full(yy.size, 0.70, dtype=np.float32), yy.ravel(), zz.ravel()))
        res_wall = detect_overhead_canopy(wall_pts)
        self.assertFalse(res_wall["overhead_blocked"])

        # 3. Overhanging tabletop directly above/ahead of Go2 (x in [0.30, 0.90], y in [-0.22, +0.22], flat z ~ 0.44m, open below!)
        tx = np.linspace(0.30, 0.90, 8, dtype=np.float32)
        ty = np.linspace(-0.22, 0.22, 6, dtype=np.float32)
        xx, tyy = np.meshgrid(tx, ty)
        table_pts = np.column_stack((xx.ravel(), tyy.ravel(), np.full(xx.size, 0.44, dtype=np.float32)))
        res_table = detect_overhead_canopy(table_pts)
        self.assertTrue(res_table["overhead_blocked"])
        self.assertLessEqual(res_table["min_x_m"], 0.35)

    def test_fused_map_forward_footprint_blocks_under_table_entry_but_allows_open_door(self) -> None:
        from ros2_rviz.go2_vlm_explorer import compute_slow_vlm_explore_cmd, is_fused_map_blocked_ahead
        from vlm.semantic_map import fuse_lidar_vlm_occupancy_grid

        w, h, res = 80, 80, 0.1
        ox, oy = -4.0, -4.0
        grid = np.zeros((h, w), dtype=np.int8)
        landmarks = [
            {"label": "table", "category": "surface", "state": "none", "position_xy": [0.85, 0.0]},
            {"label": "door", "category": "door", "state": "open", "position_xy": [0.0, 1.0], "approach_xy": [0.0, 0.0]},
        ]
        fused, _ = fuse_lidar_vlm_occupancy_grid(grid.ravel().tolist(), w, h, res, (ox, oy), landmarks, [])

        # Facing +X toward stamped table at (0.85, 0.0) -> blocked!
        self.assertTrue(is_fused_map_blocked_ahead(fused, w, h, res, (ox, oy), (0.0, 0.0, 0.0)))
        # Facing +Y toward carved open door at (0.0, 1.0) -> clear!
        self.assertFalse(is_fused_map_blocked_ahead(fused, w, h, res, (ox, oy), (0.0, 0.0, math.pi / 2.0)))

        # Command check: map_footprint_blocked turns away instead of driving under table!
        clear_sec = {"front": 2.5, "front_left": 2.0, "left": 2.0, "rear": 2.0, "right": 1.2, "front_right": 1.2}
        vx, vyaw, why = compute_slow_vlm_explore_cmd(
            clear_sec, 1.0, None, 0.0, scan_valid=True, map_footprint_blocked=True
        )
        self.assertEqual(vx, 0.0)
        self.assertEqual(why, "MAP_TABLE_AVOID_TURN")
        self.assertNotEqual(vyaw, 0.0)

        # Overhead canopy check -> immediate backup!
        vx_ov, _, why_ov = compute_slow_vlm_explore_cmd(
            clear_sec, 1.0, None, 0.0, scan_valid=True, overhead_blocked=True
        )
        self.assertLess(vx_ov, 0.0)
        self.assertEqual(why_ov, "OVERHEAD_TABLE_BACKUP")

    def test_map_escape_planner_routes_out_of_cluttered_table_pocket_to_open_corridor(self) -> None:
        from ros2_rviz.go2_vlm_explorer import compute_slow_vlm_explore_cmd, find_map_escape_anchor

        # 120x120 @ 0.1m (origin (-6, -6)): wide-open corridor along y in [-2, +2], x in [-4, +4];
        # Go2 trapped inside a tight table/chair pocket at (-3.5, +2.6) whose center is painted occupied (90)!
        w, h, res = 120, 120, 0.1
        ox, oy = -6.0, -6.0
        grid = np.full((h, w), 100, dtype=np.int16)
        grid[40:80, 20:100] = 0     # Wide-open 4m-wide corridor (y in [-2, +2])
        grid[80:95, 22:32] = 0      # Tight 1.0m pocket off the corridor (x in [-3.8, -2.8], y in [2.0, 3.5])
        grid[84:90, 24:29] = 90     # Stamped table footprint right around robot at (-3.3, +2.7)!

        esc = find_map_escape_anchor(
            grid.ravel().tolist(),
            w,
            h,
            res,
            (ox, oy),
            (-3.3, 2.7),
            trail_xy=[(-2.5, 0.5), (-3.0, 1.8)],
        )
        self.assertIsNotNone(esc)
        anchor_xy, wp_xy = esc
        # Escape anchor MUST land out in the wide-open corridor (y <= 1.6), NOT stay in the tight pocket!
        self.assertLessEqual(anchor_xy[1], 1.6)
        self.assertIsNotNone(wp_xy)

        # Tactical controller obeys escape_bearing_rad cleanly with MAP_ESCAPE_WALK
        clear_sec = {"front": 2.0, "front_left": 1.8, "left": 1.8, "rear": 1.5, "right": 1.8, "front_right": 1.8}
        vx_e, vy_e, why_e = compute_slow_vlm_explore_cmd(
            clear_sec, 1.0, None, 1.2, scan_valid=True, escape_bearing_rad=0.10
        )
        self.assertEqual(why_e, "MAP_ESCAPE_WALK")
        self.assertGreater(vx_e, 0.20)

    def test_small_6x6_room_finishes_cleanly_without_120s_wander(self) -> None:
        from ros2_rviz.go2_vlm_explorer import MACRO_WARMUP_SEC, step_explore_phase

        # Small 6x6m room completely mapped by t=42s (< old 120s hardcoded stall!) -> transitions immediately to LOOP_RETURN!
        self.assertLessEqual(MACRO_WARMUP_SEC, 30.0)
        next_phase, reason = step_explore_phase(
            "MACRO_EXPLORE",
            elapsed_sec=42.0,
            max_duration_sec=600.0,
            est_return_sec=25.0,
            no_frontier_sec=12.0,
            since_new_target_sec=18.0,
            queued_doors_count=0,
            has_active_door=False,
        )
        self.assertEqual(next_phase, "LOOP_RETURN")
        self.assertEqual(reason, "macro_exhausted_empty_queue")

    def test_large_50x50_hall_planning_grid_and_dijkstra_stay_fast(self) -> None:
        import time as _time
        from ros2_rviz.go2_vlm_explorer import _build_planning_grid, compute_dijkstra_cost_fields

        # Huge 50m x 50m venue at 0.05m resolution (1000 x 1000 = 1,000,000 fine cells)
        w, h, res = 1000, 1000, 0.05
        grid = np.zeros((h, w), dtype=np.int16)
        grid[0, :] = 100
        grid[-1, :] = 100
        grid[:, 0] = 100
        grid[:, -1] = 100
        glist = grid.ravel().tolist()

        pg = _build_planning_grid(glist, w, h, res, (-25.0, -25.0))
        self.assertIsNotNone(pg)
        _, hc, wc, eff_res, _, _, _ = pg
        self.assertLessEqual(eff_res, 0.305)
        self.assertLessEqual(hc * wc, 40000)

        t0 = _time.monotonic()
        dijk = compute_dijkstra_cost_fields(glist, w, h, res, (-25.0, -25.0), (0.0, 0.0))
        dt_ms = (_time.monotonic() - t0) * 1000.0
        self.assertIsNotNone(dijk)
        self.assertLess(dt_ms, 800.0)

    def test_global_low_battery_forces_loop_return_from_macro_and_gap(self) -> None:
        from ros2_rviz.go2_vlm_explorer import GLOBAL_MIN_BATTERY_SOC_PCT, step_explore_phase

        self.assertEqual(GLOBAL_MIN_BATTERY_SOC_PCT, 5.0)
        # >= 5% battery continues exploring normally
        p_ok, r_ok = step_explore_phase(
            "MACRO_EXPLORE",
            elapsed_sec=60.0,
            max_duration_sec=600.0,
            est_return_sec=30.0,
            no_frontier_sec=0.0,
            since_new_target_sec=0.0,
            queued_doors_count=2,
            has_active_door=False,
            battery_soc_pct=5.0,
        )
        self.assertEqual(p_ok, "MACRO_EXPLORE")
        self.assertIsNone(r_ok)

        # < 5% battery forces immediate LOOP_RETURN from BOTH MACRO_EXPLORE and GAP_EXPLOIT!
        for ph in ("MACRO_EXPLORE", "GAP_EXPLOIT"):
            p_low, r_low = step_explore_phase(
                ph,
                elapsed_sec=60.0,
                max_duration_sec=600.0,
                est_return_sec=30.0,
                no_frontier_sec=0.0,
                since_new_target_sec=0.0,
                queued_doors_count=2,
                has_active_door=True,
                battery_soc_pct=4.5,
            )
            self.assertEqual(p_low, "LOOP_RETURN")
            self.assertEqual(r_low, "low_battery_return")

    def test_auto_save_cli_flag_generic_room_type_and_site_launcher_syntax(self) -> None:
        import subprocess as _sp
        from ros2_rviz.go2_vlm_explorer import build_arg_parser
        from vlm.vlm_client import convert_qwen3_detections_to_soma

        args = build_arg_parser().parse_args(["--auto-save-map", "lab_floor2", "--min-battery-soc", "5.0"])
        self.assertEqual(args.auto_save_map, "lab_floor2")
        self.assertEqual(args.min_battery_soc, 5.0)

        # Generic non-office room_type labeling
        sc_room = convert_qwen3_detections_to_soma([{"label": "table", "bbox_2d": [200, 300, 600, 800]}])
        self.assertEqual(sc_room["room_type"], "room")
        sc_empty = convert_qwen3_detections_to_soma([])
        self.assertEqual(sc_empty["room_type"], "indoor")

        # Turnkey site launcher exists & passes bash -n syntax check
        sh_path = REPO_ROOT / "scripts" / "launch_go2_autonomous_site.sh"
        self.assertTrue(sh_path.exists())
        proc = _sp.run(["bash", "-n", str(sh_path)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_wide_open_corridor_floor_zero_never_false_triggers_furniture_and_prefers_vlm_frontier(self) -> None:
        from ros2_rviz.go2_vlm_explorer import (
            FurnitureGuardState,
            MAP_ESCAPE_COOLDOWN_SEC,
            compute_slow_vlm_explore_cmd,
        )

        self.assertGreaterEqual(MAP_ESCAPE_COOLDOWN_SEC, 20.0)
        # Wide-open LiDAR corridor (front=2.5m, narrow=4.5m) with GrabCut floor=0% must NOT false-trigger furniture turn!
        fg = FurnitureGuardState(persist_frames=1)
        self.assertFalse(fg.evaluate_path_blocked(narrow_front_m=4.5, front_m=2.5, floor_area_frac=0.0))
        self.assertFalse(fg.update(True, narrow_front_m=4.5, front_m=2.5, floor_area_frac=0.0))

        # When both EXPLORE GOAL (frontier) and VLM floor path are present & aligned, uses VLM_FRONTIER_WALK!
        now_u = 1700000000.0
        scene = {
            "timestamp": now_u,
            "cognitive_action": "CONTINUE_AUTONOMOUS",
            "floor_path": {"polygon_area_fraction": 0.32, "polygon_center_uv": [0.48, 0.72]},
            "projected_objects": [],
        }
        clear_sec = {"front": 3.0, "front_left": 2.2, "left": 2.0, "rear": 2.0, "right": 2.0, "front_right": 2.2}
        vx, _, why = compute_slow_vlm_explore_cmd(
            clear_sec, 1.0, scene, frontier_bearing_rad=0.15, now_unix=now_u, scan_valid=True
        )
        self.assertIn(why, ("VLM_FRONTIER_WALK", "VLM_CORRIDOR_CRUISE"))
        self.assertGreater(vx, 0.30)

    def test_fused_map_guard_ignores_slam_walls_100_and_only_blocks_furniture_85_94(self) -> None:
        from ros2_rviz.go2_vlm_explorer import is_fused_map_blocked_ahead

        w, h, res = 60, 60, 0.1
        ox, oy = -3.0, -3.0
        # SLAM wall (100) at x=+0.55m directly ahead -> MUST NOT trigger semantic furniture guard!
        grid_wall = np.zeros((h, w), dtype=np.int16)
        grid_wall[25:35, 35:37] = 100
        self.assertFalse(is_fused_map_blocked_ahead(grid_wall.ravel().tolist(), w, h, res, (ox, oy), (0.0, 0.0, 0.0)))

        # Stamped table (90) at x=+0.55m -> MUST trigger semantic furniture guard!
        grid_tbl = np.zeros((h, w), dtype=np.int16)
        grid_tbl[28:32, 34:37] = 90
        self.assertTrue(is_fused_map_blocked_ahead(grid_tbl.ravel().tolist(), w, h, res, (ox, oy), (0.0, 0.0, 0.0)))

    def test_unverified_door_never_squeezes_before_vlm_verify_completes(self) -> None:
        from ros2_rviz.go2_vlm_explorer import DoorVerifyController, compute_slow_vlm_explore_cmd

        clear_sec = {"front": 1.6, "front_left": 1.5, "left": 1.5, "rear": 2.0, "right": 1.5, "front_right": 1.5}
        gap = {"valid_scan": True, "narrow_front_m": 2.4, "front_bumper_blocked": False, "rear_clear": True, "gap_found": True, "gap_width_m": 0.95, "gap_bearing_rad": 0.05, "gap_center_front_m": 2.4}

        # With door_needs_verify=True: MUST approach staging cleanly (DOOR_VERIFY_APPROACH), NEVER OPEN_DOOR_SQUEEZE!
        vx_u, _, why_u = compute_slow_vlm_explore_cmd(
            clear_sec, 1.0, None, None, scan_valid=True, open_door_bearing_rad=0.05, doorway_gap=gap, door_needs_verify=True
        )
        self.assertEqual(why_u, "DOOR_VERIFY_APPROACH")
        self.assertNotIn("SQUEEZE", why_u)
        self.assertGreater(vx_u, 0.20)

        # Once verified (door_needs_verify=False): OPEN_DOOR_SQUEEZE engages cleanly!
        _, _, why_v = compute_slow_vlm_explore_cmd(
            clear_sec, 1.0, None, None, scan_valid=True, open_door_bearing_rad=0.05, doorway_gap=gap, door_needs_verify=False
        )
        self.assertEqual(why_v, "OPEN_DOOR_SQUEEZE")

        # Default staging tolerance is >= 1.0m so Go2 stops & aligns reliably in front of the opening
        ctrl = DoorVerifyController()
        self.assertGreaterEqual(ctrl.staging_tol_m, 1.0)

    def test_far_lidar_unexplored_side_ray_attracts_explore_goal_and_turns_to_look(self) -> None:
        from ros2_rviz.go2_vlm_explorer import (
            compute_slow_vlm_explore_cmd,
            find_best_frontier_bearing,
            find_longest_clear_lidar_bearing,
        )

        # Side ray at +75 deg penetrating 6.5m into unknown (-1) space -> high unexplored_hit_frac
        w, h, res = 160, 160, 0.1
        grid = np.full((h, w), -1, dtype=np.int16)
        grid[70:90, 70:110] = 0   # Free mapped corridor along +X
        grid[80:105, 75:90] = 0   # Side opening toward +Y (unknown beyond y > +2.5m)
        angles = np.linspace(-math.pi, math.pi, 360, endpoint=False)
        ranges = np.full(360, 1.2, dtype=np.float64)
        ranges[np.abs(angles - math.radians(75.0)) <= math.radians(18.0)] = 6.5

        ll = find_longest_clear_lidar_bearing(
            ranges.tolist(), float(angles[0]), float(angles[1] - angles[0]),
            robot_xy_yaw=(0.0, 0.0, 0.0), grid_data=grid.ravel().tolist(), width=w, height=h, resolution=res, origin_xy=(-8.0, -8.0),
            return_unexplored_frac=True,
        )
        self.assertIsNotNone(ll)
        self.assertGreaterEqual(ll[2], 0.45)

        # Tactical controller turns to look down unexplored side ray when no forward frontier exists!
        clear_sec = {"front": 2.0, "front_left": 2.0, "left": 3.5, "rear": 2.0, "right": 1.2, "front_right": 1.2}
        vx, vyaw, why = compute_slow_vlm_explore_cmd(
            clear_sec, 1.0, None, frontier_bearing_rad=2.4, scan_valid=True,
            long_lidar_bearing_rad=ll[0], long_lidar_unexplored=True,
        )
        self.assertEqual(why, "LONG_LIDAR_EXPLORE_TURN")
        self.assertGreater(vyaw, 0.5)

        # Preferred far-LiDAR bearing boosts aligned frontier in find_best_frontier_bearing()
        f_pick = find_best_frontier_bearing(
            grid.ravel().tolist(), w, h, res, (-8.0, -8.0), (0.0, 0.0, 0.0),
            preferred_lidar_bearing_rad=math.pi / 2.0,
        )
        self.assertIsNotNone(f_pick)

    def test_door_queue_dedup_22m_and_frontier_commit_survives_brief_chair_avoid(self) -> None:
        from ros2_rviz.go2_vlm_explorer import (
            DOOR_AVOID_DEFER_HITS,
            DOOR_DEDUP_RADIUS_M,
            DeferredDoorQueue,
            FRONTIER_AVOID_BLACKLIST_HITS,
        )

        self.assertGreaterEqual(DOOR_DEDUP_RADIUS_M, 2.0)
        self.assertGreaterEqual(FRONTIER_AVOID_BLACKLIST_HITS, 5)
        self.assertGreaterEqual(DOOR_AVOID_DEFER_HITS, 5)

        # Two noisy wall-shadow detections 1.9m apart on the SAME wall normal merge into 1 gap!
        q = DeferredDoorQueue()
        _, ev1 = q.enqueue((0.0, 5.0), (0.0, 6.5), (0.0, 4.1), math.pi / 2.0, needs_vlm_verify=True)
        _, ev2 = q.enqueue((1.9, 5.0), (1.9, 6.5), (1.9, 4.1), math.pi / 2.0, needs_vlm_verify=True)
        self.assertIsNotNone(ev1)
        self.assertIsNone(ev2)
        self.assertEqual(q.pending_count(), 1)


if __name__ == "__main__":
    unittest.main()
