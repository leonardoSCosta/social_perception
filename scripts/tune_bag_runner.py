#!/usr/bin/env python3
"""Foreground supervisor for offline rosbag tuning of social_perception & nav2_proxemic_layer.

Avoids POSIX non-interactive shell backgrounding ('&' SIG_IGN) so that a single Ctrl+C
(or closing the RViz window) deterministically terminates ros2 bag play, RViz2, and all
launched ROS 2 nodes without leaving orphan or respawning processes.
"""

import argparse
import os
import signal
import subprocess
import sys
import time
from typing import Optional


def _parse_bool(val: str) -> bool:
    return val.strip().lower() in ("true", "1", "yes", "on")


def _reset_signals_in_new_session() -> None:
    os.setsid()
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGQUIT, signal.SIG_DFL)


def _pgid_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _terminate_process_group(proc: Optional[subprocess.Popen], sig_first: int = signal.SIGINT) -> None:
    if proc is None:
        return
    pgid = proc.pid
    if not _pgid_alive(pgid) and proc.poll() is not None:
        return

    for sig, timeout_s in ((sig_first, 2.5), (signal.SIGTERM, 1.2), (signal.SIGKILL, 0.5)):
        if _pgid_alive(pgid):
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                break
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if proc.poll() is not None and not _pgid_alive(pgid):
                return
            time.sleep(0.05)


def _terminate_single_proc(proc: Optional[subprocess.Popen]) -> None:
    if proc is None or proc.poll() is not None:
        return
    for sig, timeout_s in ((signal.SIGINT, 1.5), (signal.SIGTERM, 1.0), (signal.SIGKILL, 0.5)):
        if proc.poll() is not None:
            return
        try:
            proc.send_signal(sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=timeout_s)
            return
        except subprocess.TimeoutExpired:
            continue


def main() -> int:
    parser = argparse.ArgumentParser(description="Social Perception Offline Bag Tuning Supervisor")
    parser.add_argument("--bag", required=True, help="Path to the rosbag2 directory or file")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["lidar", "body", "tracker", "all"],
        help="Pipeline stage to validate: lidar | body | tracker | all",
    )
    parser.add_argument("--rviz-config", required=True, help="Path to social_navigation.rviz")
    parser.add_argument("--params-file", required=True, help="Path to social_perception.yaml")
    parser.add_argument("--proxemic-params-file", required=True, help="Path to proxemic_tuning_costmap.yaml")
    parser.add_argument("--rate", default="1.0", help="Playback rate factor for ros2 bag play")
    parser.add_argument("--loop", default="true", help="Loop bag playback (true/false)")
    parser.add_argument("--enable-rviz", default="true", help="Open RViz2 (true/false)")
    parser.add_argument("--enable-proxemic-costmap", default="", help="Optional override for proxemic costmap")
    parser.add_argument("--enable-lidar", default="", help="Optional override for lidar_leg_detector_node")
    parser.add_argument("--enable-body", default="", help="Optional override for body_detector_2d_node")
    parser.add_argument("--bag-args", default="", help="Extra arguments appended to ros2 bag play")
    args = parser.parse_args()

    if not os.path.exists(args.bag):
        print(f"[tune_bag] Erro: bag não encontrada em '{args.bag}'", file=sys.stderr)
        return 1

    launch_cmd = [
        "ros2", "launch", "social_perception", "tune_bag.launch.py",
        f"stage:={args.stage}",
        f"rviz_config:={args.rviz_config}",
        f"params_file:={args.params_file}",
        f"proxemic_params_file:={args.proxemic_params_file}",
        f"enable_rviz:={args.enable_rviz}",
    ]
    if args.enable_proxemic_costmap.strip():
        launch_cmd.append(f"enable_proxemic_costmap:={args.enable_proxemic_costmap.strip()}")
    if args.enable_lidar.strip():
        launch_cmd.append(f"enable_lidar_detector:={args.enable_lidar.strip()}")
    if args.enable_body.strip():
        launch_cmd.append(f"enable_body_detector:={args.enable_body.strip()}")

    bag_cmd = [
        "ros2", "bag", "play", args.bag,
        "--clock", "100",
        "-d", "0.5",
        "-r", str(args.rate),
    ]

    new_cam_xyz = [0.08, 0.0, 1.41]
    new_cam_rpy = [0.0, 0.08, 0.0]
    optical_frame_rpy = [-1.2091996, 1.2091996, -1.2091996]

    tf2_cmd = [
        "ros2",
        "run",
        "tf2_ros",
        "static_transform_publisher",
        "--x",
        str(new_cam_xyz[0]),
        "--y",
        str(new_cam_xyz[1]),
        "--z",
        str(new_cam_xyz[2]),
        "--roll",
        str(new_cam_rpy[0]),
        "--pitch",
        str(new_cam_rpy[1]),
        "--yaw",
        str(new_cam_rpy[2]),
        "--frame-id",
        "base_link",
        "--child-frame-id",
        "camera_rgb_top_link"
    ]

    tf2_optical_cmd = [
        "ros2",
        "run",
        "tf2_ros",
        "static_transform_publisher",
        "--x",
        str(0.0),
        "--y",
        str(0.0),
        "--z",
        str(0.0),
        "--roll",
        str(optical_frame_rpy[0]),
        "--pitch",
        str(optical_frame_rpy[1]),
        "--yaw",
        str(optical_frame_rpy[2]),
        "--frame-id",
        "camera_rgb_top_link",
        "--child-frame-id",
        "camera_rgb_top_optical_frame"
    ]

    tf2_footprint_cmd = [
        "ros2",
        "run",
        "tf2_ros",
        "static_transform_publisher",
        "--x",
        str(0.0),
        "--y",
        str(0.0),
        "--z",
        str(0.0),
        "--roll",
        str(0.0),
        "--pitch",
        str(0.0),
        "--yaw",
        str(0.0),
        "--frame-id",
        "base_footprint",
        "--child-frame-id",
        "base_link"
    ]

    tf2_scan_cmd = [
        "ros2",
        "run",
        "tf2_ros",
        "static_transform_publisher",
        "--x",
        str(0.05),
        "--y",
        str(0.0),
        "--z",
        str(0.2),
        "--roll",
        str(0.0),
        "--pitch",
        str(3.1415927),
        "--yaw",
        str(0.0),
        "--frame-id",
        "base_link",
        "--child-frame-id",
        "base_scan_front"
    ]

    loop_enabled = _parse_bool(args.loop)
    if loop_enabled:
        bag_cmd.append("--loop")
    if not sys.stdin.isatty():
        bag_cmd.append("--disable-keyboard-controls")
    if args.bag_args.strip():
        bag_cmd.extend(args.bag_args.strip().split())

    bag_cmd.extend([
        "--remap",
        "/people:=/bag_recorded/people",
        "/social_perception/lidar_detections:=/bag_recorded/lidar_detections",
        "/social_perception/lidar_markers:=/bag_recorded/lidar_markers",
        "/social_perception/body_markers:=/bag_recorded/body_markers",
        "/social_perception/body_detections_image:=/bag_recorded/body_detections_image",
        "/social_perception/markers:=/bag_recorded/markers",
        "/social_perception/lock_markers:=/bag_recorded/lock_markers",
        "/social_perception/groups:=/bag_recorded/groups",
        "/humans/bodies/tracked:=/bag_recorded/humans/bodies/tracked",
        "/humans/persons/tracked:=/bag_recorded/humans/persons/tracked",
        "/humans/groups/tracked:=/bag_recorded/humans/groups/tracked",
        "/local_costmap/proxemic_grid:=/bag_recorded/proxemic_grid",
        "/local_costmap/proxemic_grid_updates:=/bag_recorded/proxemic_grid_updates",
        "/tf_static:=/tf_static_old",
    ])

    launch_proc: Optional[subprocess.Popen] = None
    bag_proc: Optional[subprocess.Popen] = None
    tf2_proc: Optional[subprocess.Popen] = None
    tf2_optical_proc: Optional[subprocess.Popen] = None
    tf2_footprint_proc: Optional[subprocess.Popen] = None
    tf2_scan_proc: Optional[subprocess.Popen] = None
    shutting_down = False

    def _shutdown_all() -> None:
        nonlocal shutting_down
        if shutting_down:
            return
        shutting_down = True
        print("\n[tune_bag] Encerrando ros2 bag play, RViz e nós de percepção...", flush=True)
        _terminate_single_proc(bag_proc)
        _terminate_single_proc(tf2_proc)
        _terminate_single_proc(tf2_optical_proc)
        _terminate_single_proc(tf2_footprint_proc)
        _terminate_single_proc(tf2_scan_proc)
        _terminate_process_group(launch_proc, signal.SIGINT)

    def _on_signal(signum: int, _frame) -> None:
        _shutdown_all()
        sys.exit(0 if signum == signal.SIGINT else 128 + signum)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    print(
        f"[tune_bag] Iniciando estágio '{args.stage}' | bag='{args.bag}' | "
        f"rate={args.rate}x | loop={loop_enabled}",
        flush=True,
    )

    try:
        tf2_proc = subprocess.Popen(tf2_cmd)
        tf2_optical_proc = subprocess.Popen(tf2_optical_cmd)
        tf2_footprint_proc = subprocess.Popen(tf2_footprint_cmd)
        tf2_scan_proc = subprocess.Popen(tf2_scan_cmd)
        launch_proc = subprocess.Popen(
            launch_cmd,
            stdin=subprocess.DEVNULL,
            preexec_fn=_reset_signals_in_new_session,
        )

        # Give RViz2 & perception nodes time to open /tf_static and /map subscriptions
        startup_wait = 2.5 if _parse_bool(args.enable_rviz) else 1.5
        t_ready = time.monotonic() + startup_wait
        while time.monotonic() < t_ready:
            if launch_proc.poll() is not None:
                print("[tune_bag] Launch encerrou prematuramente.", file=sys.stderr)
                return launch_proc.returncode or 1
            time.sleep(0.1)

        bag_proc = subprocess.Popen(bag_cmd)

        while True:
            if launch_proc.poll() is not None:
                # RViz closed or launch exited -> stop bag playback immediately
                break
            if tf2_proc.poll() is not None:
                # tf2 closed or launch exited -> stop bag playback immediately
                break
            if tf2_optical_proc.poll() is not None:
                # tf2 closed or launch exited -> stop bag playback immediately
                break
            if tf2_footprint_proc.poll() is not None:
                # tf2 closed or launch exited -> stop bag playback immediately
                break
            if tf2_scan_proc.poll() is not None:
                # tf2 closed or launch exited -> stop bag playback immediately
                break

            if bag_proc.poll() is not None:
                if _parse_bool(args.enable_rviz) and not loop_enabled:
                    print(
                        "[tune_bag] Reprodução concluída. Feche o RViz ou pressione Ctrl+C para sair.",
                        flush=True,
                    )
                    while launch_proc.poll() is None:
                        time.sleep(0.2)
                break

            time.sleep(0.15)
    finally:
        _shutdown_all()

    return 0


if __name__ == "__main__":
    sys.exit(main())

