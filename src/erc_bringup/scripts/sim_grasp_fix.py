#!/usr/bin/env python3
"""Simulation-only aid that carries a correctly grasped book with the hand.

The simulated gripper's passive mimic joints cannot hold a book reliably. This
node does not attach bodies or rescue a missed grasp: on a close command it only
selects a book already within ``reach_m`` of the grasping link. It records the
book's complete pose relative to that link, then reproduces that relative pose
while the hand translates and rotates.
"""

import math
import queue
import subprocess
import sys
import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectory


WORLD = "erc_world"
GRIPPER_TOPICS = (
    "/gripper_left_controller/joint_trajectory",
    "/gripper_left_controller_raw/joint_trajectory",
)
FINGER = "gripper_left_finger_joint"
GRASP_LINK = "gripper_left_grasping_link"
BASE_LINK_Z = 0.0762
CLOSING_BELOW = 0.020
OPENING_ABOVE = 0.040


def gz(*args, timeout=15):
    """Run one Gazebo CLI request, returning no data on simulator failure."""
    try:
        return subprocess.run(
            ["gz", *args], capture_output=True, text=True, timeout=timeout,
            check=False,
        ).stdout
    except Exception:  # noqa: BLE001 - the simulator may be busy or gone
        return ""


def quat_mul(a, b):
    """Multiply (x, y, z, w) quaternions: rotation ``a`` after ``b``."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_conj(q):
    """Invert a unit quaternion."""
    return (-q[0], -q[1], -q[2], q[3])


def quat_rotate(q, vector):
    """Rotate a three-vector by a unit quaternion."""
    x, y, z, _ = quat_mul(
        quat_mul(q, (vector[0], vector[1], vector[2], 0.0)),
        quat_conj(q),
    )
    return (x, y, z)


class GraspFix(Node):
    """Follow the gripper with a book that was genuinely inside its jaws."""

    def __init__(self):
        super().__init__("sim_grasp_fix")
        self.declare_parameter("reach_m", 0.09)
        self.declare_parameter("world", WORLD)
        self.declare_parameter("follow_hz", 5.0)
        self.reach = float(self.get_parameter("reach_m").value)
        self.world = str(self.get_parameter("world").value)
        follow_hz = float(self.get_parameter("follow_hz").value)

        self.held = None
        self.offset = None
        self.rel_quat = None
        self.books = {}
        self.book_quats = {}
        self.robot_pose = None
        self.attach_asked = False

        self.buf = Buffer()
        self.listener = TransformListener(self.buf, self)
        for topic in GRIPPER_TOPICS:
            self.create_subscription(JointTrajectory, topic, self._on_gripper, 10)
        self.pub_state = self.create_publisher(String, "/grasp_fix/holding", 10)

        # Gazebo CLI calls block, so callbacks only enqueue work.
        self.work = queue.Queue()
        self.worker = threading.Thread(target=self._serve, daemon=True)
        self.worker.start()
        self.create_timer(3.0, lambda: self._ask("poses"))
        self.create_timer(
            1.0 / max(follow_hz, 0.5), lambda: self._ask("follow"))
        self.create_timer(1.0, self._report)
        self.get_logger().info(
            "simulation grasp fix up: close within %.0f mm; follow at %.0f Hz"
            % (self.reach * 1000, follow_hz))

    def _ask(self, job):
        if self.work.qsize() < 3:
            self.work.put(job)

    def _serve(self):
        while True:
            job = self.work.get()
            try:
                if job == "poses":
                    self._read_poses()
                elif job == "pick":
                    self._pick()
                elif job == "follow":
                    self._follow()
            except Exception as exc:  # noqa: BLE001 - worker must survive
                self.get_logger().error("grasp fix worker: %s" % exc)

    def _read_poses(self):
        raw = gz(
            "topic", "-e", "-t",
            "/world/%s/dynamic_pose/info" % self.world, "-n", "1")
        if not raw:
            return

        poses, name, section, fields = {}, None, None, {}
        for line in raw.splitlines():
            line = line.strip()
            if line.startswith('name: "'):
                if name and "px" in fields:
                    poses[name] = dict(fields)
                name, section, fields = line.split('"')[1], None, {}
            elif line.startswith("position"):
                section = "p"
            elif line.startswith("orientation"):
                section = "q"
            elif name and section and ":" in line:
                key, _, value = line.partition(":")
                key = key.strip()
                if key in ("x", "y", "z", "w"):
                    tag = section + key
                    if tag not in fields:
                        try:
                            fields[tag] = float(value)
                        except ValueError:
                            pass
        if name and "px" in fields:
            poses[name] = dict(fields)

        books = {
            name: (pose["px"], pose["py"], pose["pz"])
            for name, pose in poses.items()
            if name.startswith("book_")
            and {"px", "py", "pz"} <= set(pose)
        }
        if books:
            self.books = books
        quats = {
            name: (pose["qx"], pose["qy"], pose["qz"], pose["qw"])
            for name, pose in poses.items()
            if name.startswith("book_")
            and {"qx", "qy", "qz", "qw"} <= set(pose)
        }
        if quats:
            self.book_quats = quats

        robot = poses.get("tiago_pro")
        required = {"px", "py", "pz", "qx", "qy", "qz", "qw"}
        if robot and required <= set(robot):
            yaw = math.atan2(
                2.0 * (robot["qw"] * robot["qz"]
                       + robot["qx"] * robot["qy"]),
                1.0 - 2.0 * (robot["qy"] ** 2 + robot["qz"] ** 2),
            )
            self.robot_pose = (
                robot["px"], robot["py"], robot["pz"], yaw)

    def _grasp_link_world_pose(self):
        try:
            tf = self.buf.lookup_transform(
                "base_link", GRASP_LINK, rclpy.time.Time())
        except Exception:  # noqa: BLE001 - TF may not be ready
            return None, None
        if self.robot_pose is None:
            return None, None

        bx, by, bz, yaw = self.robot_pose
        base_quat = (
            0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))
        translation = tf.transform.translation
        shift = quat_rotate(
            base_quat, (translation.x, translation.y, translation.z))
        position = (
            bx + shift[0],
            by + shift[1],
            bz + BASE_LINK_Z + shift[2],
        )
        rotation = tf.transform.rotation
        link_quat = quat_mul(
            base_quat, (rotation.x, rotation.y, rotation.z, rotation.w))
        return position, link_quat

    def _on_gripper(self, msg):
        if FINGER not in msg.joint_names or not msg.points:
            return
        index = list(msg.joint_names).index(FINGER)
        try:
            asked = float(msg.points[0].positions[index])
        except (IndexError, TypeError):
            return

        if asked <= CLOSING_BELOW and self.held is None and not self.attach_asked:
            self.attach_asked = True
            self._ask("pick")
        elif asked >= OPENING_ABOVE:
            if self.held is not None:
                self.get_logger().info("released %s" % self.held)
            self.held = None
            self.offset = None
            self.rel_quat = None
            self.attach_asked = False

    def _pick(self):
        # Refresh immediately so a live gripper is not compared with a 3 s-old base.
        self._read_poses()
        link_position, link_quat = self._grasp_link_world_pose()
        if link_position is None or link_quat is None:
            self.get_logger().warn("no full pose for %s" % GRASP_LINK)
            self.attach_asked = False
            return

        best, best_gap = None, None
        for name, position in self.books.items():
            gap = math.dist(link_position, position)
            if best_gap is None or gap < best_gap:
                best, best_gap = name, gap
        if best is None or best_gap > self.reach:
            self.get_logger().info(
                "jaws closed; nearest book is %s mm away (limit %.0f mm)"
                % ("unknown" if best_gap is None else "%.0f" % (best_gap * 1000),
                   self.reach * 1000))
            self.attach_asked = False
            return

        book_quat = self.book_quats.get(best)
        if book_quat is None:
            self.get_logger().warn("no orientation for %s" % best)
            self.attach_asked = False
            return
        book = self.books[best]
        inverse = quat_conj(link_quat)
        self.offset = quat_rotate(
            inverse,
            (book[0] - link_position[0],
             book[1] - link_position[1],
             book[2] - link_position[2]),
        )
        self.rel_quat = quat_mul(inverse, book_quat)
        self.held = best
        self.get_logger().info(
            "picked up %s, %.0f mm from the grasping link"
            % (best, best_gap * 1000))

    def _follow(self):
        if self.held is None or self.offset is None or self.rel_quat is None:
            return
        link_position, link_quat = self._grasp_link_world_pose()
        if link_position is None or link_quat is None:
            return
        shift = quat_rotate(link_quat, self.offset)
        position = tuple(a + b for a, b in zip(link_position, shift))
        orientation = quat_mul(link_quat, self.rel_quat)
        gz(
            "service", "-s", "/world/%s/set_pose" % self.world,
            "--reqtype", "gz.msgs.Pose",
            "--reptype", "gz.msgs.Boolean",
            "--timeout", "800",
            "--req",
            'name: "%s", position: {x: %f, y: %f, z: %f}, '
            'orientation: {x: %f, y: %f, z: %f, w: %f}'
            % (
                self.held, *position, *orientation,
            ),
            timeout=3,
        )

    def _report(self):
        self.pub_state.publish(String(data=self.held or ""))


def main():
    rclpy.init()
    node = GraspFix()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
