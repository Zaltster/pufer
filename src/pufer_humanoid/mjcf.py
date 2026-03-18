"""Load the Unitree G1 MJCF model, inject sensors + world geometry."""
from __future__ import annotations

from pathlib import Path

from .specs import JOINT_ORDER

# Path to the G1 model directory
_G1_DIR = Path(__file__).parent / "g1"
_G1_MODEL = _G1_DIR / "g1_with_hands.xml"

# ---------------------------------------------------------------------------
# Foot contact sensor sites — 4 per foot, positioned on the sole
# The G1 foot body is left/right_ankle_roll_link
# Existing foot contact spheres are at:
#   (-0.05, ±0.025, -0.03) and (0.12, ±0.03, -0.03)
# We place touch sensor sites at matching positions.
# ---------------------------------------------------------------------------

_FOOT_CONTACT_SITES = {
    "left_ankle_roll_link": [
        ("left_heel_inner_site", "-0.05 0.025 -0.03"),
        ("left_heel_outer_site", "-0.05 -0.025 -0.03"),
        ("left_toe_inner_site", "0.12 0.03 -0.03"),
        ("left_toe_outer_site", "0.12 -0.03 -0.03"),
    ],
    "right_ankle_roll_link": [
        ("right_heel_inner_site", "-0.05 0.025 -0.03"),
        ("right_heel_outer_site", "-0.05 -0.025 -0.03"),
        ("right_toe_inner_site", "0.12 0.03 -0.03"),
        ("right_toe_outer_site", "0.12 -0.03 -0.03"),
    ],
}

CONTACT_SENSOR_NAMES = (
    "left_heel_inner_contact", "left_heel_outer_contact",
    "left_toe_inner_contact", "left_toe_outer_contact",
    "right_heel_inner_contact", "right_heel_outer_contact",
    "right_toe_inner_contact", "right_toe_outer_contact",
)

# F/T sensor sites — wrists and ankles
_FT_SITES = {
    "left_ankle_pitch_link": ("left_ankle_ft_site", "0 0 0.005"),
    "right_ankle_pitch_link": ("right_ankle_ft_site", "0 0 0.005"),
    "left_wrist_yaw_link": ("left_wrist_ft_site", "0 0 0"),
    "right_wrist_yaw_link": ("right_wrist_ft_site", "0 0 0"),
}

FT_SENSOR_NAMES = ("left_ankle_ft", "right_ankle_ft", "left_wrist_ft", "right_wrist_ft")

# Fingertip sites — on the last link of each finger
_FINGERTIP_SITES = {
    "left_hand_thumb_2_link": ("left_thumb_tip_site", "0 -0.026 0"),
    "left_hand_middle_1_link": ("left_middle_tip_site", "0.026 0 0"),
    "left_hand_index_1_link": ("left_index_tip_site", "0.026 0 0"),
    "right_hand_thumb_2_link": ("right_thumb_tip_site", "0 0.026 0"),
    "right_hand_middle_1_link": ("right_middle_tip_site", "0.026 0 0"),
    "right_hand_index_1_link": ("right_index_tip_site", "0.026 0 0"),
}

FINGERTIP_SENSOR_NAMES = (
    "left_thumb_tip_contact", "left_middle_tip_contact", "left_index_tip_contact",
    "right_thumb_tip_contact", "right_middle_tip_contact", "right_index_tip_contact",
)

# Camera specs — mounted on torso (G1 head is a geom on torso_link)
_CAMERAS = [
    ('name="head_rgb" pos="0.06 0.025 0.36" xyaxes="0 -1 0 0.5 0 1" fovy="58"'),
    ('name="head_depth" pos="0.06 -0.025 0.36" xyaxes="0 -1 0 0.5 0 1" fovy="58"'),
    ('name="chest_depth" pos="0.08 0.0 0.20" xyaxes="0 -1 0 0.3 0 1" fovy="75"'),
]


def _build_sensor_sites_xml() -> dict[str, str]:
    """Build a mapping of body_name -> XML to inject into that body."""
    injections: dict[str, str] = {}

    # Foot contact sites
    for body, sites in _FOOT_CONTACT_SITES.items():
        lines = []
        for site_name, pos in sites:
            lines.append(
                f'<site name="{site_name}" type="sphere" pos="{pos}" '
                f'size="0.008" group="3" rgba="0.9 0.3 0.3 0.5"/>'
            )
        injections[body] = "\n                  ".join(lines)

    # F/T sensor sites
    for body, (site_name, pos) in _FT_SITES.items():
        ft_xml = (
            f'<site name="{site_name}" type="sphere" pos="{pos}" '
            f'size="0.008" group="3" rgba="0.95 0.4 0.1 0.7"/>'
        )
        injections[body] = injections.get(body, "") + "\n                  " + ft_xml

    # Fingertip sites
    for body, (site_name, pos) in _FINGERTIP_SITES.items():
        tip_xml = (
            f'<site name="{site_name}" type="sphere" pos="{pos}" '
            f'size="0.006" group="3" rgba="0.9 0.3 0.3 0.5"/>'
        )
        injections[body] = injections.get(body, "") + "\n                  " + tip_xml

    return injections


def _build_extra_sensors_xml() -> str:
    """Build XML for all additional sensors to append to the <sensor> block."""
    lines = []

    # IMU magnetometer (on torso IMU site — already exists as imu_in_torso)
    lines.append('<magnetometer name="imu_magnetometer" site="imu_in_torso"/>')

    # Joint position / velocity / torque sensors for all 43 joints
    for jname in JOINT_ORDER:
        lines.append(f'<jointpos name="{jname}_qpos" joint="{jname}"/>')
        lines.append(f'<jointvel name="{jname}_qvel" joint="{jname}"/>')
        lines.append(f'<actuatorfrc name="{jname}_torque" actuator="{jname}"/>')

    # Foot contact touch sensors
    for contact_name in CONTACT_SENSOR_NAMES:
        site_name = contact_name.replace("_contact", "_site")
        lines.append(f'<touch name="{contact_name}" site="{site_name}"/>')

    # F/T sensors (force + torque at each site)
    for ft_name in FT_SENSOR_NAMES:
        lines.append(f'<force name="{ft_name}_force" site="{ft_name}_site"/>')
        lines.append(f'<torque name="{ft_name}_torque" site="{ft_name}_site"/>')

    # Fingertip touch sensors
    for tip_name in FINGERTIP_SENSOR_NAMES:
        site_name = tip_name.replace("_contact", "_site")
        lines.append(f'<touch name="{tip_name}" site="{site_name}"/>')

    return "\n    ".join(lines)


def _world_geometry(world: str) -> str:
    if world == "clinic_corridor":
        return (
            '<geom name="floor" type="plane" pos="0 0 0" size="8 8 0.1" rgba="0.92 0.94 0.96 1" friction="1.20 0.02 0.01"/>\n'
            '    <geom name="wall_left" type="box" pos="0 1.35 1.15" size="6.0 0.05 1.15" rgba="0.85 0.87 0.90 1" contype="1" conaffinity="1"/>\n'
            '    <geom name="wall_right" type="box" pos="0 -1.35 1.15" size="6.0 0.05 1.15" rgba="0.85 0.87 0.90 1" contype="1" conaffinity="1"/>\n'
            '    <geom name="wall_front" type="box" pos="6.0 0 1.15" size="0.05 1.35 1.15" rgba="0.85 0.87 0.90 1" contype="1" conaffinity="1"/>\n'
            '    <geom name="exam_table" type="box" pos="3.2 -0.65 0.42" size="0.75 0.30 0.42" rgba="0.70 0.78 0.84 1" contype="1" conaffinity="1"/>'
        )
    return '<geom name="floor" type="plane" pos="0 0 0" size="8 8 0.1" rgba="0.92 0.94 0.96 1" friction="1.20 0.02 0.01"/>'


def build_scene_xml(world: str = "flat_floor") -> str:
    """Load the G1 XML and inject sensors, cameras, world geometry, and lighting."""
    xml = _G1_MODEL.read_text()

    # Fix meshdir to absolute path
    assets_dir = str(_G1_DIR / "assets")
    xml = xml.replace('meshdir="assets"', f'meshdir="{assets_dir}"')

    # --- Inject sensor sites into body elements ---
    site_injections = _build_sensor_sites_xml()
    for body_name, site_xml in site_injections.items():
        # Find the body tag and inject sites just before its first child body or closing
        marker = f'<body name="{body_name}"'
        idx = xml.find(marker)
        if idx < 0:
            continue
        # Find the closing </body> for this body — inject before it
        # Safer: inject right after the last <geom> or <site> in this body
        # Find next </body> after this body tag
        # Strategy: find the body's closing tag by looking for the next </body> at same level
        # Simpler: inject after the last <site> or <geom> line within this body
        # Most reliable: inject after the body's last existing <site> or <geom>
        # For simplicity, find the body tag line and inject after the next <geom or <site line
        body_start = idx
        # Find the next </body> after this position
        search_start = body_start + len(marker)
        # Find first child <body or </body>
        next_child_body = xml.find("<body ", search_start)
        next_close_body = xml.find("</body>", search_start)

        # Insert before whichever comes first
        if next_child_body >= 0 and next_child_body < next_close_body:
            insert_pos = next_child_body
        else:
            insert_pos = next_close_body

        xml = xml[:insert_pos] + f"                  {site_xml}\n" + xml[insert_pos:]

    # --- Inject cameras into torso_link body ---
    cam_xml = "\n".join(f"                  <camera {cam}/>" for cam in _CAMERAS)
    torso_marker = '<body name="torso_link"'
    torso_idx = xml.find(torso_marker)
    if torso_idx >= 0:
        # Find first child <body after torso_link
        search_from = torso_idx + len(torso_marker)
        first_child = xml.find("<body ", search_from)
        if first_child >= 0:
            xml = xml[:first_child] + cam_xml + "\n" + xml[first_child:]

    # --- Inject extra sensors into <sensor> block ---
    extra_sensors = _build_extra_sensors_xml()
    xml = xml.replace("</sensor>", f"    {extra_sensors}\n  </sensor>")

    # --- Inject world geometry and lighting into worldbody ---
    world_geoms = _world_geometry(world)
    world_injection = (
        f'<light name="scene_sun" pos="1 -1 4.5" dir="-0.1 0.1 -1" directional="true" castshadow="true"/>\n'
        f'    <light name="scene_fill" pos="-2 2 3" dir="0.3 -0.3 -1" directional="true" diffuse="0.3 0.3 0.35" castshadow="false"/>\n'
        f'    <camera name="overview" pos="2.2 -2.0 1.45" xyaxes="0.672 0.740 0 -0.322 0.292 0.900"/>\n'
        f'    {world_geoms}\n'
    )
    xml = xml.replace("<worldbody>", f"<worldbody>\n    {world_injection}", 1)

    return xml


# Keep backward-compatible name
def build_mjcf(world: str = "flat_floor") -> str:
    return build_scene_xml(world)
