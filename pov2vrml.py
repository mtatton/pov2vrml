#!/usr/bin/env python3
"""Small POV-Ray to VRML97 converter with a Tkinter front end.

This is intentionally conservative: it converts common geometry directly,
approximates shapes VRML has no primitive for, and reports warnings instead of
failing hard when it meets POV-Ray features that need a full renderer.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import random
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional


Vec3 = tuple[float, float, float]
ColorEntry = tuple[Vec3, float]
APP_NAME = "Dark POV2WRL converter"
# The gallery POV renders are 4:3; POV camera expressions use these symbols.
POV_RENDER_IMAGE_WIDTH = 4.0
POV_RENDER_IMAGE_HEIGHT = 3.0
POV_RENDER_ASPECT_RATIO = POV_RENDER_IMAGE_WIDTH / POV_RENDER_IMAGE_HEIGHT
POV_INTENTIONAL_GLOW_INFO_TRUE = "pov2vrml:intentionalGlow=true"
POV_INTENTIONAL_GLOW_INFO_FALSE = "pov2vrml:intentionalGlow=false"
POV_NO_SHADOW_PREFIX = "POV_NO_SHADOW_"
DARK_BG = "#050505"
DARK_PANEL = "#101010"
DARK_FIELD = "#000000"
DARK_BORDER = "#2a2a2a"
DARK_TEXT = "#b8b8b8"
DARK_MUTED = "#777777"
DARK_SELECT = "#303030"
DARK_BUTTON = "#1a1a1a"


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def fmt(value: float) -> str:
    if abs(value) < 1e-10:
        value = 0.0
    text = f"{value:.8g}"
    return "0" if text == "-0" else text


def vec_fmt(vec: Iterable[float]) -> str:
    return " ".join(fmt(v) for v in vec)


def v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_mul(a: Vec3, scalar: float) -> Vec3:
    return (a[0] * scalar, a[1] * scalar, a[2] * scalar)


def v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_len(a: Vec3) -> float:
    return math.sqrt(v_dot(a, a))


def v_norm(a: Vec3, fallback: Vec3 = (0.0, 1.0, 0.0)) -> Vec3:
    length = v_len(a)
    if length < 1e-12:
        return fallback
    return (a[0] / length, a[1] / length, a[2] / length)


def pov_to_vrml_vector(vec: Vec3) -> Vec3:
    return (vec[0], vec[1], -vec[2])


def pov_to_vrml_point(point: Vec3) -> Vec3:
    return pov_to_vrml_vector(point)


def axis_angle_between(src: Vec3, dst: Vec3) -> tuple[Vec3, float]:
    src_n = v_norm(src)
    dst_n = v_norm(dst)
    dot = clamp(v_dot(src_n, dst_n), -1.0, 1.0)
    if dot > 1.0 - 1e-10:
        return ((0.0, 1.0, 0.0), 0.0)
    if dot < -1.0 + 1e-10:
        axis = v_cross(src_n, (1.0, 0.0, 0.0))
        if v_len(axis) < 1e-10:
            axis = v_cross(src_n, (0.0, 0.0, 1.0))
        return (v_norm(axis), math.pi)
    return (v_norm(v_cross(src_n, dst_n)), math.acos(dot))


def matrix_to_axis_angle(matrix: tuple[Vec3, Vec3, Vec3]) -> tuple[Vec3, float]:
    trace = matrix[0][0] + matrix[1][1] + matrix[2][2]
    angle = math.acos(clamp((trace - 1.0) / 2.0, -1.0, 1.0))
    if angle < 1e-10:
        return ((0.0, 1.0, 0.0), 0.0)
    if abs(math.pi - angle) < 1e-6:
        xx = max(0.0, (matrix[0][0] + 1.0) / 2.0)
        yy = max(0.0, (matrix[1][1] + 1.0) / 2.0)
        zz = max(0.0, (matrix[2][2] + 1.0) / 2.0)
        xy = (matrix[0][1] + matrix[1][0]) / 4.0
        xz = (matrix[0][2] + matrix[2][0]) / 4.0
        yz = (matrix[1][2] + matrix[2][1]) / 4.0
        if xx >= yy and xx >= zz:
            x = math.sqrt(xx)
            axis = (x, xy / x if x else 0.0, xz / x if x else 0.0)
        elif yy >= zz:
            y = math.sqrt(yy)
            axis = (xy / y if y else 0.0, y, yz / y if y else 0.0)
        else:
            z = math.sqrt(zz)
            axis = (xz / z if z else 0.0, yz / z if z else 0.0, z)
        return (v_norm(axis), angle)
    axis = (
        matrix[2][1] - matrix[1][2],
        matrix[0][2] - matrix[2][0],
        matrix[1][0] - matrix[0][1],
    )
    return (v_norm(axis), angle)


def basis_from_y(direction: Vec3) -> tuple[Vec3, Vec3, Vec3]:
    y_axis = v_norm(direction)
    helper = (1.0, 0.0, 0.0) if abs(y_axis[0]) < 0.9 else (0.0, 0.0, 1.0)
    z_axis = v_norm(v_cross(helper, y_axis))
    x_axis = v_norm(v_cross(y_axis, z_axis))
    return x_axis, y_axis, z_axis


def camera_forward(camera: "Camera") -> Vec3:
    if camera.look_at is not None:
        return v_norm(v_sub(camera.look_at, camera.location), v_norm(camera.direction, (0.0, 0.0, 1.0)))
    return v_norm(camera.direction, (0.0, 0.0, 1.0))


def camera_orientation(camera: "Camera") -> tuple[Vec3, float]:
    forward = pov_to_vrml_vector(camera_forward(camera))
    up_hint = v_norm(pov_to_vrml_vector(camera.sky), v_norm(pov_to_vrml_vector(camera.up), (0.0, 1.0, 0.0)))
    up = v_sub(up_hint, v_mul(forward, v_dot(up_hint, forward)))
    if v_len(up) < 1e-8:
        up_hint = v_norm(pov_to_vrml_vector(camera.up), (0.0, 1.0, 0.0))
        up = v_sub(up_hint, v_mul(forward, v_dot(up_hint, forward)))
    if v_len(up) < 1e-8:
        up_hint = (1.0, 0.0, 0.0) if abs(forward[0]) < 0.9 else (0.0, 0.0, 1.0)
        up = v_sub(up_hint, v_mul(forward, v_dot(up_hint, forward)))
    up = v_norm(up, (0.0, 1.0, 0.0))
    right = v_norm(v_cross(forward, up), (1.0, 0.0, 0.0))
    back = v_mul(forward, -1.0)
    matrix = (
        (right[0], up[0], back[0]),
        (right[1], up[1], back[1]),
        (right[2], up[2], back[2]),
    )
    return matrix_to_axis_angle(matrix)


def pov_horizontal_angle_to_vrml_field_of_view(angle_deg: float, right: Vec3, up: Vec3) -> float:
    """Convert POV's horizontal camera angle to VRML's minimum view angle."""
    horizontal_angle = math.radians(angle_deg)
    right_len = v_len(right)
    up_len = v_len(up)
    if right_len > 1e-10 and up_len > 1e-10:
        horizontal_angle = 2.0 * math.atan((up_len / right_len) * math.tan(horizontal_angle / 2.0))
    return max(1e-6, min(math.pi - 1e-6, horizontal_angle))


def camera_field_of_view(camera: "Camera") -> float:
    return pov_horizontal_angle_to_vrml_field_of_view(camera.angle_deg, camera.right, camera.up)


def escape_vrml_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


@dataclass
class Token:
    kind: str
    value: str
    line: int
    col: int
    raw_text: Optional[str] = None

    def is_ident(self, *names: str) -> bool:
        if self.kind != "IDENT":
            return False
        if not names:
            return True
        low = self.value.lower()
        return any(low == name.lower() for name in names)


class PovSyntaxError(Exception):
    pass


class Tokenizer:
    SYMBOLS = set("{}<>,;=()[]+-*/")

    def __init__(self, text: str) -> None:
        self.text = text
        self.i = 0
        self.line = 1
        self.col = 1

    def tokenize(self) -> list[Token]:
        tokens: list[Token] = []
        while self.i < len(self.text):
            ch = self.text[self.i]
            if ch.isspace():
                self._advance_ws(ch)
                continue
            if ch == "/" and self._peek(1) == "/":
                self._skip_line_comment()
                continue
            if ch == "/" and self._peek(1) == "*":
                self._skip_block_comment()
                continue
            if ch == '"':
                tokens.append(self._string())
                continue
            if self._starts_number():
                tokens.append(self._number())
                continue
            if ch.isalpha() or ch == "_" or ch == "#":
                tokens.append(self._ident())
                continue
            if ch in self.SYMBOLS:
                tokens.append(Token("SYMBOL", ch, self.line, self.col))
                self._advance(ch)
                continue
            tokens.append(Token("SYMBOL", ch, self.line, self.col))
            self._advance(ch)
        tokens.append(Token("EOF", "", self.line, self.col))
        return tokens

    def _peek(self, offset: int) -> str:
        pos = self.i + offset
        return self.text[pos] if pos < len(self.text) else ""

    def _advance(self, ch: str) -> None:
        self.i += 1
        if ch == "\n":
            self.line += 1
            self.col = 1
        else:
            self.col += 1

    def _advance_ws(self, ch: str) -> None:
        self._advance(ch)

    def _skip_line_comment(self) -> None:
        while self.i < len(self.text) and self.text[self.i] != "\n":
            self._advance(self.text[self.i])

    def _skip_block_comment(self) -> None:
        self._advance("/")
        self._advance("*")
        while self.i < len(self.text):
            ch = self.text[self.i]
            if ch == "*" and self._peek(1) == "/":
                self._advance("*")
                self._advance("/")
                return
            self._advance(ch)

    def _string(self) -> Token:
        line, col = self.line, self.col
        self._advance('"')
        chars: list[str] = []
        while self.i < len(self.text):
            ch = self.text[self.i]
            if ch == '"':
                self._advance(ch)
                break
            if ch == "\\" and self._peek(1):
                self._advance(ch)
                nxt = self.text[self.i]
                chars.append({"n": "\n", "t": "\t", '"': '"', "\\": "\\"}.get(nxt, nxt))
                self._advance(nxt)
                continue
            chars.append(ch)
            self._advance(ch)
        return Token("STRING", "".join(chars), line, col)

    def _starts_number(self) -> bool:
        ch = self.text[self.i]
        nxt = self._peek(1)
        if ch.isdigit() or (ch == "." and nxt.isdigit()):
            return True
        return False

    def _number(self) -> Token:
        line, col = self.line, self.col
        start = self.i
        while self.i < len(self.text) and self.text[self.i].isdigit():
            self._advance(self.text[self.i])
        if self.i < len(self.text) and self.text[self.i] == ".":
            self._advance(".")
            while self.i < len(self.text) and self.text[self.i].isdigit():
                self._advance(self.text[self.i])
        if self.i < len(self.text) and self.text[self.i] in "eE":
            save = (self.i, self.line, self.col)
            self._advance(self.text[self.i])
            if self.i < len(self.text) and self.text[self.i] in "+-":
                self._advance(self.text[self.i])
            if self.i < len(self.text) and self.text[self.i].isdigit():
                while self.i < len(self.text) and self.text[self.i].isdigit():
                    self._advance(self.text[self.i])
            else:
                self.i, self.line, self.col = save
        return Token("NUMBER", self.text[start:self.i], line, col)

    def _ident(self) -> Token:
        line, col = self.line, self.col
        start = self.i
        while self.i < len(self.text):
            ch = self.text[self.i]
            if ch.isalnum() or ch in "_#.":
                self._advance(ch)
            else:
                break
        return Token("IDENT", self.text[start:self.i], line, col)


@dataclass
class TransformOp:
    kind: str
    value: Vec3
    angle: float = 0.0

    @classmethod
    def translate(cls, vec: Vec3) -> "TransformOp":
        return cls("translate", vec)

    @classmethod
    def scale(cls, vec: Vec3) -> "TransformOp":
        return cls("scale", vec)

    @classmethod
    def rotate(cls, axis: Vec3, angle: float) -> "TransformOp":
        return cls("rotate", axis, angle)


@dataclass
class ColorStop:
    position: float
    color: Vec3
    transparency: float = 0.0


@dataclass
class TextureTransform:
    scale: Vec3 = (1.0, 1.0, 1.0)
    rotate: Vec3 = (0.0, 0.0, 0.0)
    translate: Vec3 = (0.0, 0.0, 0.0)


@dataclass
class ProceduralPigment:
    pattern: str
    color_map: list[ColorStop] = field(default_factory=list)
    layers: list[tuple[float, "ProceduralPigment"]] = field(default_factory=list)
    transform: TextureTransform = field(default_factory=TextureTransform)
    turbulence: float = 0.0
    omega: float = 0.5
    lambda_value: float = 2.0
    octaves: int = 4
    mandel_iterations: int = 16
    julia_constant: tuple[float, float] = (0.355, 0.355)
    gradient_axis: Vec3 = (1.0, 0.0, 0.0)
    brick_size: Vec3 = (8.0, 3.0, 4.5)
    mortar: float = 0.5


@dataclass
class ImageTextureRef:
    url: str


@dataclass
class NormalPattern:
    pattern: str
    strength: float = 0.05
    transform: TextureTransform = field(default_factory=TextureTransform)
    turbulence: float = 0.0


@dataclass
class InteriorSettings:
    ior: Optional[float] = None
    fade_color: Optional[Vec3] = None
    fade_distance: Optional[float] = None
    fade_power: Optional[float] = None


@dataclass
class Material:
    diffuse: Vec3 = (0.8, 0.8, 0.8)
    ambient: float = 0.2
    specular: Vec3 = (0.0, 0.0, 0.0)
    shininess: float = 0.2
    transparency: float = 0.0
    emissive: Vec3 = (0.0, 0.0, 0.0)
    pigment_color: Vec3 = (0.8, 0.8, 0.8)
    pigment_transparency: float = 0.0
    diffuse_factor: float = 1.0
    has_explicit_ambient: bool = False
    has_explicit_emission: bool = False
    scalar_emission: Optional[float] = None
    roughness_value: Optional[float] = None
    phong_size: Optional[float] = None
    metallic: bool = False
    reflection_color: Vec3 = (0.0, 0.0, 0.0)
    reflection_min: float = 0.0
    reflection_max: float = 0.0
    reflection_metallic: bool = False
    reflection_falloff: Optional[float] = None
    procedural_pigment: Optional[ProceduralPigment] = None
    image_texture: Optional[ImageTextureRef] = None
    normal_pattern: Optional[NormalPattern] = None

    def copy(self) -> "Material":
        return copy.deepcopy(self)

    def sync_diffuse_from_pigment(self) -> None:
        self.diffuse = tuple(clamp(c * self.diffuse_factor) for c in self.pigment_color)  # type: ignore[assignment]

    def apply_color(self, color: Vec3, transparency: Optional[float] = None) -> None:
        self.pigment_color = tuple(clamp(c) for c in color)  # type: ignore[assignment]
        self.pigment_transparency = clamp(transparency if transparency is not None else 0.0)
        self.transparency = self.pigment_transparency
        self.sync_diffuse_from_pigment()
        self.procedural_pigment = None
        self.image_texture = None

    def apply_procedural_pigment(self, pigment: ProceduralPigment) -> None:
        self.procedural_pigment = copy.deepcopy(pigment)
        self.image_texture = None
        fallback_color, fallback_transparency = fallback_color_for_pigment(pigment)
        self.pigment_color = fallback_color
        self.pigment_transparency = fallback_transparency
        self.transparency = fallback_transparency
        self.sync_diffuse_from_pigment()

    def apply_image_texture(self, image_texture: ImageTextureRef) -> None:
        self.image_texture = copy.deepcopy(image_texture)
        self.procedural_pigment = None

    def merge_from(self, other: "Material") -> None:
        self.diffuse = other.diffuse
        self.ambient = other.ambient
        self.specular = other.specular
        self.shininess = other.shininess
        self.transparency = other.transparency
        self.emissive = other.emissive
        self.pigment_color = other.pigment_color
        self.pigment_transparency = other.pigment_transparency
        self.diffuse_factor = other.diffuse_factor
        self.has_explicit_ambient = other.has_explicit_ambient
        self.has_explicit_emission = other.has_explicit_emission
        self.scalar_emission = other.scalar_emission
        self.roughness_value = other.roughness_value
        self.phong_size = other.phong_size
        self.metallic = other.metallic
        self.reflection_color = other.reflection_color
        self.reflection_min = other.reflection_min
        self.reflection_max = other.reflection_max
        self.reflection_metallic = other.reflection_metallic
        self.reflection_falloff = other.reflection_falloff
        self.procedural_pigment = copy.deepcopy(other.procedural_pigment)
        self.image_texture = copy.deepcopy(other.image_texture)
        self.normal_pattern = copy.deepcopy(other.normal_pattern)


@dataclass
class Node:
    kind: str
    params: dict[str, Any] = field(default_factory=dict)
    children: list["Node"] = field(default_factory=list)
    material: Optional[Material] = None
    ops: list[TransformOp] = field(default_factory=list)
    no_shadow: bool = False


@dataclass
class Camera:
    location: Vec3 = (0.0, 0.0, -10.0)
    direction: Vec3 = (0.0, 0.0, 1.0)
    look_at: Optional[Vec3] = None
    angle_deg: float = 45.0
    right: Vec3 = (POV_RENDER_ASPECT_RATIO, 0.0, 0.0)
    up: Vec3 = (0.0, 1.0, 0.0)
    sky: Vec3 = (0.0, 1.0, 0.0)


@dataclass
class Light:
    location: Vec3
    color: Vec3 = (1.0, 1.0, 1.0)
    parallel: bool = False
    point_at: Optional[Vec3] = None
    spotlight: bool = False
    radius: float = 0.7
    falloff: float = 1.0


@dataclass
class FogSettings:
    color: Vec3 = (0.8, 0.8, 0.8)
    visibility_range: float = 0.0
    fog_type: str = "EXPONENTIAL"


@dataclass
class SkyBackground:
    colors: list[Vec3] = field(default_factory=list)
    angles: list[float] = field(default_factory=list)


@dataclass
class SceneLighting:
    ambient_light: Optional[Vec3] = None
    radiosity_enabled: bool = False
    radiosity_brightness: Optional[float] = None

    def has_global_lighting(self) -> bool:
        return self.ambient_light is not None or self.radiosity_enabled


@dataclass
class Scene:
    nodes: list[Node] = field(default_factory=list)
    lights: list[Light] = field(default_factory=list)
    camera: Optional[Camera] = None
    background: Optional[Vec3] = None
    sky_background: Optional[SkyBackground] = None
    fog: Optional[FogSettings] = None
    lighting: SceneLighting = field(default_factory=SceneLighting)


@dataclass
class ConvertOptions:
    plane_size: float = 100.0
    cone_segments: int = 32
    torus_major_segments: int = 40
    torus_minor_segments: int = 14
    csg_cutout_circle_steps: int = 8
    max_csg_cutout_cells: int = 250_000
    include_comments: bool = True
    expand_macros: bool = True
    clock: float = 0.0
    max_macro_iterations: int = 500 # 100000
    max_macro_expansions: int = 20_000
    expanded_output: Optional[Path] = None
    bake_procedural_textures: bool = True
    procedural_texture_size: int = 48
    material_mode: str = "color-match"
    auto_scene_lighting: bool = True
    radiosity_fill_strength: float = 0.48
    ambient_fill_floor: float = 0.08
    add_global_sun: bool = False
    add_camera_light: bool = False
    global_sun_intensity: float = 0.85
    camera_light_intensity: float = 0.9


def camera_output_position(camera: Camera, _options: ConvertOptions) -> Vec3:
    return pov_to_vrml_point(camera.location)


CSS_WEB_COLOR_HEX: dict[str, str] = {
    "aliceblue": "f0f8ff",
    "antiquewhite": "faebd7",
    "aqua": "00ffff",
    "aquamarine": "7fffd4",
    "azure": "f0ffff",
    "beige": "f5f5dc",
    "bisque": "ffe4c4",
    "black": "000000",
    "blanchedalmond": "ffebcd",
    "blue": "0000ff",
    "blueviolet": "8a2be2",
    "brown": "a52a2a",
    "burlywood": "deb887",
    "cadetblue": "5f9ea0",
    "chartreuse": "7fff00",
    "chocolate": "d2691e",
    "coral": "ff7f50",
    "cornflowerblue": "6495ed",
    "cornsilk": "fff8dc",
    "crimson": "dc143c",
    "cyan": "00ffff",
    "darkblue": "00008b",
    "darkcyan": "008b8b",
    "darkgoldenrod": "b8860b",
    "darkgray": "a9a9a9",
    "darkgreen": "006400",
    "darkgrey": "a9a9a9",
    "darkkhaki": "bdb76b",
    "darkmagenta": "8b008b",
    "darkolivegreen": "556b2f",
    "darkorange": "ff8c00",
    "darkorchid": "9932cc",
    "darkred": "8b0000",
    "darksalmon": "e9967a",
    "darkseagreen": "8fbc8f",
    "darkslateblue": "483d8b",
    "darkslategray": "2f4f4f",
    "darkslategrey": "2f4f4f",
    "darkturquoise": "00ced1",
    "darkviolet": "9400d3",
    "deeppink": "ff1493",
    "deepskyblue": "00bfff",
    "dimgray": "696969",
    "dimgrey": "696969",
    "dodgerblue": "1e90ff",
    "firebrick": "b22222",
    "floralwhite": "fffaf0",
    "forestgreen": "228b22",
    "fuchsia": "ff00ff",
    "gainsboro": "dcdcdc",
    "ghostwhite": "f8f8ff",
    "gold": "ffd700",
    "goldenrod": "daa520",
    "gray": "808080",
    "green": "008000",
    "greenyellow": "adff2f",
    "grey": "808080",
    "honeydew": "f0fff0",
    "hotpink": "ff69b4",
    "indianred": "cd5c5c",
    "indigo": "4b0082",
    "ivory": "fffff0",
    "khaki": "f0e68c",
    "lavender": "e6e6fa",
    "lavenderblush": "fff0f5",
    "lawngreen": "7cfc00",
    "lemonchiffon": "fffacd",
    "lightblue": "add8e6",
    "lightcoral": "f08080",
    "lightcyan": "e0ffff",
    "lightgoldenrodyellow": "fafad2",
    "lightgray": "d3d3d3",
    "lightgreen": "90ee90",
    "lightgrey": "d3d3d3",
    "lightpink": "ffb6c1",
    "lightsalmon": "ffa07a",
    "lightseagreen": "20b2aa",
    "lightskyblue": "87cefa",
    "lightslategray": "778899",
    "lightslategrey": "778899",
    "lightsteelblue": "b0c4de",
    "lightyellow": "ffffe0",
    "lime": "00ff00",
    "limegreen": "32cd32",
    "linen": "faf0e6",
    "magenta": "ff00ff",
    "maroon": "800000",
    "mediumaquamarine": "66cdaa",
    "mediumblue": "0000cd",
    "mediumorchid": "ba55d3",
    "mediumpurple": "9370db",
    "mediumseagreen": "3cb371",
    "mediumslateblue": "7b68ee",
    "mediumspringgreen": "00fa9a",
    "mediumturquoise": "48d1cc",
    "mediumvioletred": "c71585",
    "midnightblue": "191970",
    "mintcream": "f5fffa",
    "mistyrose": "ffe4e1",
    "moccasin": "ffe4b5",
    "navajowhite": "ffdead",
    "navy": "000080",
    "oldlace": "fdf5e6",
    "olive": "808000",
    "olivedrab": "6b8e23",
    "orange": "ffa500",
    "orangered": "ff4500",
    "orchid": "da70d6",
    "palegoldenrod": "eee8aa",
    "palegreen": "98fb98",
    "paleturquoise": "afeeee",
    "palevioletred": "db7093",
    "papayawhip": "ffefd5",
    "peachpuff": "ffdab9",
    "peru": "cd853f",
    "pink": "ffc0cb",
    "plum": "dda0dd",
    "powderblue": "b0e0e6",
    "purple": "800080",
    "rebeccapurple": "663399",
    "red": "ff0000",
    "rosybrown": "bc8f8f",
    "royalblue": "4169e1",
    "saddlebrown": "8b4513",
    "salmon": "fa8072",
    "sandybrown": "f4a460",
    "seagreen": "2e8b57",
    "seashell": "fff5ee",
    "sienna": "a0522d",
    "silver": "c0c0c0",
    "skyblue": "87ceeb",
    "slateblue": "6a5acd",
    "slategray": "708090",
    "slategrey": "708090",
    "snow": "fffafa",
    "springgreen": "00ff7f",
    "steelblue": "4682b4",
    "tan": "d2b48c",
    "teal": "008080",
    "thistle": "d8bfd8",
    "tomato": "ff6347",
    "turquoise": "40e0d0",
    "violet": "ee82ee",
    "wheat": "f5deb3",
    "white": "ffffff",
    "whitesmoke": "f5f5f5",
    "yellow": "ffff00",
    "yellowgreen": "9acd32",
}


POV_COLOR_EXTRAS: dict[str, Vec3] = {
    "vlightgray": (0.80, 0.80, 0.80),
    "vlightgrey": (0.80, 0.80, 0.80),
    "mediumforestgreen": (0.419608, 0.556863, 0.137255),
    "mediumgoldenrod": (0.917647, 0.917647, 0.678431),
    "navyblue": (0.137255, 0.137255, 0.556863),
    "summersky": (0.22, 0.69, 0.87),
    "richblue": (0.35, 0.35, 0.67),
    "brass": (0.71, 0.65, 0.26),
    "copper": (0.72, 0.45, 0.20),
    "bronze": (0.55, 0.47, 0.14),
    "bronze2": (0.65, 0.49, 0.24),
    "brightgold": (0.85, 0.85, 0.10),
    "oldgold": (0.81, 0.71, 0.23),
    "feldspar": (0.82, 0.57, 0.46),
    "quartz": (0.85, 0.85, 0.95),
    "mica": (0.0, 0.0, 0.0),
    "neonpink": (1.00, 0.43, 0.78),
    "darkpurple": (0.53, 0.12, 0.47),
    "neonblue": (0.30, 0.30, 1.00),
    "coolcopper": (0.85, 0.53, 0.10),
    "mandarinorange": (0.89, 0.47, 0.20),
    "lightwood": (0.91, 0.76, 0.65),
    "mediumwood": (0.65, 0.50, 0.39),
    "darkwood": (0.52, 0.37, 0.26),
    "spicypink": (1.00, 0.11, 0.68),
    "semisweetchoc": (0.42, 0.26, 0.15),
    "bakerschoc": (0.36, 0.20, 0.09),
    "flesh": (0.96, 0.80, 0.69),
    "newtan": (0.92, 0.78, 0.62),
    "newmidnightblue": (0.00, 0.00, 0.61),
    "verydarkbrown": (0.35, 0.16, 0.14),
    "darkbrown": (0.36, 0.25, 0.20),
    "darktan": (0.59, 0.41, 0.31),
    "greencopper": (0.32, 0.49, 0.46),
    "dkgreencopper": (0.29, 0.46, 0.43),
    "dustyrose": (0.52, 0.39, 0.39),
    "huntersgreen": (0.13, 0.37, 0.31),
    "scarlet": (0.55, 0.09, 0.09),
    "med_purple": (0.73, 0.16, 0.96),
    "light_purple": (0.87, 0.58, 0.98),
    "very_light_purple": (0.94, 0.81, 0.99),
}


def hex_color(hex_value: str) -> Vec3:
    value = hex_value.strip().lstrip("#")
    return (
        int(value[0:2], 16) / 255.0,
        int(value[2:4], 16) / 255.0,
        int(value[4:6], 16) / 255.0,
    )


def color_lookup_keys(name: str) -> tuple[str, ...]:
    key = name.lower().replace(" ", "")
    aliases: list[str] = []

    def add(alias: str) -> None:
        if alias not in aliases:
            aliases.append(alias)

    add(key)
    add(key.replace("_", ""))
    for alias in list(aliases):
        if "gray" in alias:
            add(alias.replace("gray", "grey"))
        if "grey" in alias:
            add(alias.replace("grey", "gray"))
    return tuple(aliases)


def color_aliases(name: str) -> set[str]:
    return set(color_lookup_keys(name))


def named_color(colors: dict[str, ColorEntry], name: str) -> Optional[ColorEntry]:
    for alias in color_lookup_keys(name):
        if alias in colors:
            return colors[alias]
    return None


def add_color(
    colors: dict[str, ColorEntry],
    name: str,
    color: Vec3,
    transparency: float = 0.0,
    replace: bool = True,
) -> None:
    entry = (tuple(clamp(component) for component in color), clamp(transparency))  # type: ignore[arg-type]
    for alias in color_aliases(name):
        if replace:
            colors[alias] = entry
        else:
            colors.setdefault(alias, entry)


def grayscale_color(color: Vec3) -> Vec3:
    value = clamp(sum(clamp(component) for component in color) / 3.0)
    return (value, value, value)


def uncertain_color(candidate: Vec3) -> Vec3:
    return grayscale_color(candidate)


def build_color_names() -> dict[str, ColorEntry]:
    colors: dict[str, ColorEntry] = {}
    for name, hex_value in CSS_WEB_COLOR_HEX.items():
        add_color(colors, name, hex_color(hex_value))
    add_color(colors, "clear", (1.0, 1.0, 1.0), 1.0)
    for percent in range(5, 100, 5):
        value = percent / 100.0
        add_color(colors, f"gray{percent:02d}", (value, value, value), replace=False)
    for name, color in POV_COLOR_EXTRAS.items():
        add_color(colors, name, color, replace=False)
    return colors


COLOR_NAMES: dict[str, ColorEntry] = build_color_names()


COLOR_VALUE_KEYWORDS = {"rgb", "rgbf", "rgbt", "rgbft", "srgb", "srgbf", "srgbt", "srgbft"}
COLOR_START_KEYWORDS = {"color", "colour", *COLOR_VALUE_KEYWORDS}
KNOWN_INCLUDE_FILES = {"colors.inc", "textures.inc", "functions.inc"}


def default_color_map_for_pattern(pattern: str) -> list[ColorStop]:
    if pattern == "checker":
        return [ColorStop(0.0, (0.0, 0.0, 0.0), 0.0), ColorStop(1.0, (1.0, 1.0, 1.0), 0.0)]
    if pattern == "brick":
        return [ColorStop(0.0, (0.25, 0.25, 0.25), 0.0), ColorStop(1.0, (0.55, 0.10, 0.06), 0.0)]
    if pattern == "wood":
        return [ColorStop(0.0, (0.25, 0.12, 0.04), 0.0), ColorStop(1.0, (0.75, 0.45, 0.16), 0.0)]
    if pattern == "spherical":
        return [ColorStop(0.0, (1.0, 1.0, 1.0), 0.0), ColorStop(1.0, (0.0, 0.0, 0.0), 1.0)]
    if pattern == "marble":
        return [ColorStop(0.0, (0.15, 0.15, 0.14), 0.0), ColorStop(1.0, (0.85, 0.84, 0.78), 0.0)]
    if pattern == "radial":
        return [ColorStop(0.0, (1.0, 0.72, 0.18), 0.0), ColorStop(1.0, (0.25, 0.05, 0.0), 0.0)]
    return [ColorStop(0.0, (0.15, 0.15, 0.15), 0.0), ColorStop(1.0, (0.85, 0.85, 0.85), 0.0)]


def uncertain_color_map(candidate: Vec3 = (0.8, 0.8, 0.8), transparency: float = 0.0) -> list[ColorStop]:
    color = uncertain_color(candidate)
    return [ColorStop(0.0, color, clamp(transparency)), ColorStop(1.0, color, clamp(transparency))]


def average_color_stops(stops: list[ColorStop]) -> tuple[Vec3, float]:
    if not stops:
        return uncertain_color((0.8, 0.8, 0.8)), 0.0
    total = float(len(stops))
    color = (
        sum(stop.color[0] for stop in stops) / total,
        sum(stop.color[1] for stop in stops) / total,
        sum(stop.color[2] for stop in stops) / total,
    )
    transparency = sum(stop.transparency for stop in stops) / total
    return tuple(clamp(c) for c in color), clamp(transparency)  # type: ignore[return-value]


def weighted_average_color_stops(stops: list[ColorStop]) -> tuple[Vec3, float]:
    if not stops:
        return uncertain_color((0.8, 0.8, 0.8)), 0.0
    stops = sorted(stops, key=lambda stop: stop.position)
    if len(stops) == 1:
        stop = stops[0]
        return stop.color, stop.transparency
    total_weight = 0.0
    color = [0.0, 0.0, 0.0]
    transparency = 0.0

    def add_sample(sample: ColorStop, weight: float) -> None:
        nonlocal total_weight, transparency
        if weight <= 0.0:
            return
        total_weight += weight
        color[0] += sample.color[0] * weight
        color[1] += sample.color[1] * weight
        color[2] += sample.color[2] * weight
        transparency += sample.transparency * weight

    first = stops[0]
    add_sample(first, clamp(first.position))
    for left, right in zip(stops, stops[1:]):
        left_pos = clamp(left.position)
        right_pos = clamp(right.position)
        span = max(0.0, right_pos - left_pos)
        midpoint = ColorStop(
            (left_pos + right_pos) * 0.5,
            (
                (left.color[0] + right.color[0]) * 0.5,
                (left.color[1] + right.color[1]) * 0.5,
                (left.color[2] + right.color[2]) * 0.5,
            ),
            (left.transparency + right.transparency) * 0.5,
        )
        add_sample(midpoint, span)
    last = stops[-1]
    add_sample(last, clamp(1.0 - clamp(last.position)))
    if total_weight <= 1e-9:
        return average_color_stops(stops)
    return (
        (clamp(color[0] / total_weight), clamp(color[1] / total_weight), clamp(color[2] / total_weight)),
        clamp(transparency / total_weight),
    )


def constant_pigment(color: Vec3, transparency: float = 0.0) -> ProceduralPigment:
    stop = ColorStop(0.0, tuple(clamp(component) for component in color), clamp(transparency))  # type: ignore[arg-type]
    return ProceduralPigment("constant", [stop, ColorStop(1.0, stop.color, stop.transparency)])


def fallback_color_for_pigment(pigment: ProceduralPigment) -> tuple[Vec3, float]:
    if pigment.layers:
        total_weight = sum(max(0.0, weight) for weight, _ in pigment.layers)
        if total_weight <= 1e-9:
            return weighted_average_color_stops(pigment.color_map)
        color = [0.0, 0.0, 0.0]
        transparency = 0.0
        for weight, layer in pigment.layers:
            if weight <= 0.0:
                continue
            layer_color, layer_transparency = fallback_color_for_pigment(layer)
            color[0] += layer_color[0] * weight
            color[1] += layer_color[1] * weight
            color[2] += layer_color[2] * weight
            transparency += layer_transparency * weight
        return (
            (
                clamp(color[0] / total_weight),
                clamp(color[1] / total_weight),
                clamp(color[2] / total_weight),
            ),
            clamp(transparency / total_weight),
        )
    if pigment.pattern == "checker":
        return average_color_stops(pigment.color_map)
    return weighted_average_color_stops(pigment.color_map)


def make_average_pigment(layers: list[tuple[float, ProceduralPigment]]) -> ProceduralPigment:
    copied_layers = [(max(0.0, float(weight)), copy.deepcopy(pigment)) for weight, pigment in layers if weight > 0.0]
    pigment = ProceduralPigment("average", layers=copied_layers)
    fallback_color, fallback_transparency = fallback_color_for_pigment(pigment)
    pigment.color_map = [
        ColorStop(0.0, fallback_color, fallback_transparency),
        ColorStop(1.0, fallback_color, fallback_transparency),
    ]
    return pigment


def material_to_pigment(material: Material) -> ProceduralPigment:
    if material.procedural_pigment is not None:
        return copy.deepcopy(material.procedural_pigment)
    return constant_pigment(material.pigment_color, material.pigment_transparency)


def color_match_mode(options: "ConvertOptions") -> bool:
    return options.material_mode == "color-match"


VECTOR_NAMES: dict[str, Vec3] = {
    "x": (1.0, 0.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "z": (0.0, 0.0, 1.0),
    "u": (1.0, 0.0, 0.0),
    "v": (0.0, 1.0, 0.0),
    "o": (0.0, 0.0, 0.0),
}

SHAPE_KEYWORDS = {
    "sphere",
    "box",
    "cylinder",
    "cone",
    "torus",
    "triangle",
    "smooth_triangle",
    "disc",
    "prism",
    "mesh",
    "mesh2",
    "plane",
    "union",
    "merge",
    "difference",
    "intersection",
    "object",
    "sphere_sweep",
    "superellipsoid",
    "blob",
    "polygon",
    "isosurface",
    "julia_fractal",
    "height_field",
    "text",
}

MODIFIER_KEYWORDS = {
    "texture",
    "material",
    "pigment",
    "finish",
    "translate",
    "scale",
    "rotate",
    "matrix",
    "color",
    "colour",
    "open",
    "normal",
    "interior",
    "photons",
    "no_shadow",
    "bounded_by",
    "clipped_by",
}

PROCEDURAL_PIGMENT_PATTERNS = {
    "bozo",
    "granite",
    "wood",
    "crackle",
    "checker",
    "brick",
    "spherical",
    "mandel",
    "julia",
    "radial",
    "marble",
    "agate",
    "wrinkles",
    "gradient",
}

BRICK_PATTERN_MODIFIER_KEYWORDS = {
    "brick_size",
    "mortar",
    "scale",
    "rotate",
    "translate",
    "turbulence",
    "omega",
    "lambda",
    "octaves",
    "color_map",
    "colour_map",
    "pigment_map",
    "texture_map",
    "warp",
    "quick_color",
    "quick_colour",
}

NORMAL_PATTERNS = {
    "bumps",
    "wrinkles",
    "crackle",
    "ripples",
    "dents",
    "granite",
    "waves",
    "agate",
    "marble",
    "bozo",
}


@dataclass
class PovRandomStream:
    rng: random.Random


@dataclass
class PovArray:
    values: list[Any]

    def item(self, index: int) -> Any:
        if not self.values:
            return 0.0
        return self.values[max(0, min(len(self.values) - 1, index))]


PovValue = float | tuple[float, ...] | str | PovRandomStream | PovArray


@dataclass
class PovFunction:
    params: list[str]
    body: list[Token]
    body_with_eof: list[Token] = field(init=False)

    def __post_init__(self) -> None:
        self.body_with_eof = self.body + [Token("EOF", "", 0, 0)]


@dataclass
class PovMacro:
    name: str
    params: list[str]
    body: list[Token]


def value_is_vector(value: PovValue) -> bool:
    return isinstance(value, tuple)


def value_as_scalar(value: PovValue) -> float:
    if isinstance(value, PovRandomStream):
        raise ValueError("random stream is not numeric")
    if isinstance(value, PovArray):
        raise ValueError("array is not numeric")
    if isinstance(value, tuple):
        return float(value[0]) if value else 0.0
    if isinstance(value, str):
        raise ValueError(f"'{value}' is not numeric")
    return float(value)


def value_as_vector(value: PovValue) -> tuple[float, ...]:
    if isinstance(value, PovRandomStream):
        raise ValueError("random stream is not a vector")
    if isinstance(value, PovArray):
        raise ValueError("array is not a vector")
    if isinstance(value, tuple):
        return tuple(float(v) for v in value)
    if isinstance(value, str):
        raise ValueError(f"'{value}' is not a vector")
    return (float(value), float(value), float(value))


def value_to_pov(value: PovValue) -> str:
    if isinstance(value, PovRandomStream):
        return "0"
    if isinstance(value, PovArray):
        return "0"
    if isinstance(value, tuple):
        return "<" + ", ".join(fmt(float(v)) for v in value) + ">"
    if isinstance(value, str):
        return value
    return fmt(float(value))


def component_from_vector(value: PovValue, component: str) -> float:
    vec = value_as_vector(value)
    index = {"x": 0, "red": 0, "u": 0, "y": 1, "green": 1, "v": 1, "z": 2, "blue": 2}.get(component.lower())
    if index is None or index >= len(vec):
        raise ValueError(f"unknown vector component '.{component}'")
    return float(vec[index])


def apply_binary_op(left: PovValue, op: str, right: PovValue) -> PovValue:
    if isinstance(left, (str, PovArray)) or isinstance(right, (str, PovArray)):
        raise ValueError(f"cannot apply '{op}' to symbolic value")
    if value_is_vector(left) or value_is_vector(right):
        left_vec = value_as_vector(left)
        right_vec = value_as_vector(right)
        size = max(len(left_vec), len(right_vec))

        def item(vec: tuple[float, ...], index: int) -> float:
            if len(vec) == 1:
                return vec[0]
            return vec[index] if index < len(vec) else 0.0

        result: list[float] = []
        for idx in range(size):
            a = item(left_vec, idx)
            b = item(right_vec, idx)
            if op == "+":
                result.append(a + b)
            elif op == "-":
                result.append(a - b)
            elif op == "*":
                result.append(a * b)
            elif op == "/":
                result.append(a / b if abs(b) > 1e-12 else 0.0)
        return tuple(result)
    a = value_as_scalar(left)
    b = value_as_scalar(right)
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        return a / b if abs(b) > 1e-12 else 0.0
    raise ValueError(f"unknown operator '{op}'")


class ExpressionEvaluator:
    def __init__(
        self,
        tokens: list[Token],
        start: int = 0,
        values: Optional[dict[str, PovValue]] = None,
        functions: Optional[dict[str, PovFunction]] = None,
    ) -> None:
        self.tokens = tokens
        self.i = start
        self.values = values if values is not None else {}
        self.functions = functions if functions is not None else {}

    def peek(self, offset: int = 0) -> Token:
        idx = min(self.i + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def advance(self) -> Token:
        token = self.peek()
        if token.kind != "EOF":
            self.i += 1
        return token

    def match_symbol(self, value: str) -> bool:
        if self.peek().kind == "SYMBOL" and self.peek().value == value:
            self.advance()
            return True
        return False

    def parse_expression(self) -> PovValue:
        return self.parse_additive()

    def parse_condition(self) -> bool:
        left = self.parse_expression()
        token = self.peek()
        if token.kind != "SYMBOL" or token.value not in {"<", ">", "="}:
            return abs(value_as_scalar(left)) > 1e-12
        op = self.advance().value
        if op in {"<", ">"} and self.match_symbol("="):
            op += "="
        elif op == "<" and self.match_symbol(">"):
            op = "!="
        right = self.parse_expression()
        a = value_as_scalar(left)
        b = value_as_scalar(right)
        if op == "<":
            return a < b
        if op == "<=":
            return a <= b
        if op == ">":
            return a > b
        if op == ">=":
            return a >= b
        if op == "!=":
            return abs(a - b) > 1e-10
        return abs(a - b) <= 1e-10

    def parse_additive(self) -> PovValue:
        value = self.parse_multiplicative()
        while self.peek().kind == "SYMBOL" and self.peek().value in {"+", "-"}:
            op = self.advance().value
            rhs = self.parse_multiplicative()
            value = apply_binary_op(value, op, rhs)
        return value

    def parse_multiplicative(self) -> PovValue:
        value = self.parse_unary()
        while self.peek().kind == "SYMBOL" and self.peek().value in {"*", "/"}:
            op = self.advance().value
            rhs = self.parse_unary()
            value = apply_binary_op(value, op, rhs)
        return value

    def parse_unary(self) -> PovValue:
        if self.match_symbol("+"):
            return self.parse_unary()
        if self.match_symbol("-"):
            value = self.parse_unary()
            if isinstance(value, tuple):
                return tuple(-float(v) for v in value)
            if isinstance(value, str):
                raise ValueError(f"cannot negate symbolic value '{value}'")
            return -float(value)
        return self.parse_primary()

    def parse_primary(self) -> PovValue:
        token = self.advance()
        if token.kind == "NUMBER":
            return float(token.value)
        if token.kind == "SYMBOL" and token.value == "(":
            value = self.parse_expression()
            self.match_symbol(")")
            return value
        if token.kind == "SYMBOL" and token.value == "<":
            values: list[float] = []
            while self.peek().kind != "EOF" and not self.match_symbol(">"):
                if self.match_symbol(","):
                    continue
                values.append(value_as_scalar(self.parse_expression()))
                self.match_symbol(",")
            return tuple(values)
        if token.kind == "IDENT":
            name = token.value
            if self.match_symbol("("):
                args = self.parse_call_args()
                return self.call_function(name, args)
            value = self.lookup_name(name)
            while self.match_symbol("["):
                index = int(value_as_scalar(self.parse_expression()))
                self.match_symbol("]")
                if not isinstance(value, PovArray):
                    raise ValueError(f"'{name}' is not an array")
                value = value.item(index)
            return value
        raise ValueError(f"expected expression, found '{token.value or token.kind}'")

    def parse_call_args(self) -> list[PovValue]:
        args: list[PovValue] = []
        while self.peek().kind != "EOF" and not self.match_symbol(")"):
            if self.match_symbol(","):
                continue
            args.append(self.parse_expression())
            self.match_symbol(",")
        return args

    def lookup_name(self, name: str) -> PovValue:
        if "." in name:
            base, component = name.split(".", 1)
            return component_from_vector(self.lookup_name(base), component)
        if name in self.values:
            return self.values[name]
        low = name.lower()
        if low in self.values:
            return self.values[low]
        return name

    def call_function(self, name: str, args: list[PovValue]) -> PovValue:
        low = name.lower()
        fn = self.functions.get(low)
        if fn is None:
            fn = self.functions.get(name)
        if fn is not None:
            values = dict(self.values)
            for param, arg in zip(fn.params, args):
                values[param] = arg
            return ExpressionEvaluator(fn.body_with_eof, 0, values, self.functions).parse_expression()
        if low == "seed":
            try:
                seed_value = int(value_as_scalar(args[0])) if args else 0
            except Exception:
                seed_value = 0
            return PovRandomStream(random.Random(seed_value))
        if low == "rand":
            if args and isinstance(args[0], PovRandomStream):
                return args[0].rng.random()
            try:
                seed_value = int(value_as_scalar(args[0])) if args else 0
            except Exception:
                seed_value = 0
            return random.Random(seed_value).random()

        def scalar(index: int) -> float:
            return value_as_scalar(args[index])

        def vector(index: int) -> tuple[float, ...]:
            return value_as_vector(args[index])

        if low == "sin":
            return math.sin(scalar(0))
        if low == "cos":
            return math.cos(scalar(0))
        if low == "tan":
            return math.tan(scalar(0))
        if low == "asin":
            return math.asin(scalar(0))
        if low == "acos":
            return math.acos(scalar(0))
        if low == "atan":
            return math.atan(scalar(0))
        if low == "atan2":
            return math.atan2(scalar(0), scalar(1))
        if low == "sqrt":
            return math.sqrt(max(0.0, scalar(0)))
        if low == "pow":
            return math.pow(scalar(0), scalar(1))
        if low == "exp":
            return math.exp(scalar(0))
        if low == "ln":
            return math.log(max(scalar(0), 1e-300))
        if low == "log":
            return math.log10(max(scalar(0), 1e-300))
        if low == "degrees":
            return math.degrees(scalar(0))
        if low == "radians":
            return math.radians(scalar(0))
        if low == "int":
            return math.trunc(scalar(0))
        if low == "abs":
            return abs(scalar(0))
        if low == "floor":
            return math.floor(scalar(0))
        if low == "ceil":
            return math.ceil(scalar(0))
        if low == "frac":
            value = scalar(0)
            return value - math.floor(value)
        if low == "min":
            return min(value_as_scalar(arg) for arg in args)
        if low == "max":
            return max(value_as_scalar(arg) for arg in args)
        if low == "mod":
            if len(args) < 2:
                return 0.0
            divisor = scalar(1)
            return math.fmod(scalar(0), divisor) if abs(divisor) > 1e-12 else 0.0
        if low == "vlength":
            vec = vector(0)
            return v_len((vec[0], vec[1], vec[2]))
        if low == "vnormalize":
            vec = vector(0)
            return v_norm((vec[0], vec[1], vec[2]))
        if low == "vdot":
            a, b = vector(0), vector(1)
            return v_dot((a[0], a[1], a[2]), (b[0], b[1], b[2]))
        if low == "vcross":
            a, b = vector(0), vector(1)
            return v_cross((a[0], a[1], a[2]), (b[0], b[1], b[2]))
        raise ValueError(f"unknown function '{name}'")


def split_top_level(tokens: list[Token], separator: str = ",") -> list[list[Token]]:
    parts: list[list[Token]] = [[]]
    paren = angle = brace = bracket = 0
    for token in tokens:
        if token.kind == "SYMBOL":
            if token.value == "(":
                paren += 1
            elif token.value == ")":
                paren = max(0, paren - 1)
            elif token.value == "<":
                angle += 1
            elif token.value == ">":
                angle = max(0, angle - 1)
            elif token.value == "{":
                brace += 1
            elif token.value == "}":
                brace = max(0, brace - 1)
            elif token.value == "[":
                bracket += 1
            elif token.value == "]":
                bracket = max(0, bracket - 1)
            elif token.value == separator and not (paren or angle or brace or bracket):
                parts.append([])
                continue
        parts[-1].append(token)
    return parts


def expression_from_tokens(
    tokens: list[Token],
    values: dict[str, PovValue],
    functions: dict[str, PovFunction],
) -> PovValue:
    if not tokens:
        return 0.0
    return ExpressionEvaluator(tokens + [Token("EOF", "", 0, 0)], 0, values, functions).parse_expression()


def condition_from_tokens(
    tokens: list[Token],
    values: dict[str, PovValue],
    functions: dict[str, PovFunction],
) -> bool:
    if not tokens:
        return False
    return ExpressionEvaluator(tokens + [Token("EOF", "", 0, 0)], 0, values, functions).parse_condition()


def default_expression_values(clock: float = 0.0) -> dict[str, PovValue]:
    values: dict[str, PovValue] = {
        "pi": math.pi,
        "clock": clock,
        "version": 3.7,
        "image_width": POV_RENDER_IMAGE_WIDTH,
        "image_height": POV_RENDER_IMAGE_HEIGHT,
    }
    values.update({name: vec for name, vec in VECTOR_NAMES.items()})
    for name, (color, transparency) in COLOR_NAMES.items():
        values[name] = (*color, transparency)
    return values


class PovMacroExpander:
    def __init__(self, text: str, source_name: str, options: ConvertOptions) -> None:
        self.tokens = Tokenizer(text).tokenize()
        self.source_name = source_name
        self.options = options
        self.macros: dict[str, PovMacro] = {}
        self.functions: dict[str, PovFunction] = {}
        self.values = default_expression_values(options.clock)
        self.warnings: list[str] = []
        self.expanded_calls = 0
        self.macro_limit_warned = False
        self.break_requested = False

    def expand(self) -> tuple[str, list[str]]:
        tokens, warnings = self.expand_to_tokens()
        return self.tokens_to_raw_text(tokens), warnings

    def expand_to_tokens(self) -> tuple[list[Token], list[str]]:
        tokens = self.expand_tokens(self.tokens[:-1], dict(self.values), emit_declarations=True)
        return tokens, self.warnings

    def warn(self, message: str, token: Optional[Token] = None) -> None:
        token = token or Token("EOF", "", 0, 0)
        self.warnings.append(f"{self.source_name}:{token.line}:{token.col}: {message}")

    def expand_tokens(self, tokens: list[Token], env: dict[str, PovValue], emit_declarations: bool) -> list[Token]:
        out: list[Token] = []
        i = 0
        while i < len(tokens):
            token = tokens[i]
            if token.is_ident("#version") and i + 1 < len(tokens) and tokens[i + 1].kind == "NUMBER":
                env["version"] = float(tokens[i + 1].value)
                self.values["version"] = env["version"]
            if token.is_ident("#macro"):
                i = self.collect_macro(tokens, i)
                continue
            if token.is_ident("#ifdef", "#ifndef"):
                i, block_text = self.expand_ifdef(tokens, i, env, token.is_ident("#ifndef"))
                out.extend(block_text)
                continue
            if token.is_ident("#declare", "#local"):
                i, declaration_text = self.process_declaration(tokens, i, env, emit_declarations)
                if declaration_text:
                    out.extend(declaration_text)
                continue
            if token.is_ident("#while"):
                i, block_text = self.expand_while(tokens, i, env)
                out.extend(block_text)
                if self.break_requested:
                    return out
                continue
            if token.is_ident("#for"):
                i, block_text = self.expand_for(tokens, i, env)
                out.extend(block_text)
                if self.break_requested:
                    return out
                continue
            if token.is_ident("#if"):
                i, block_text = self.expand_if(tokens, i, env)
                out.extend(block_text)
                if self.break_requested:
                    return out
                continue
            if token.is_ident("#switch"):
                i, block_text = self.expand_switch(tokens, i, env)
                out.extend(block_text)
                if self.break_requested:
                    return out
                continue
            if token.is_ident("#end", "#else"):
                i += 1
                continue
            if token.is_ident("#break"):
                self.break_requested = True
                return out
            if token.kind == "IDENT" and token.value in self.macros and i + 1 < len(tokens) and tokens[i + 1].value == "(":
                args, i = self.read_call_arguments(tokens, i + 1)
                out.extend(self.expand_macro_call(token.value, args, env, token))
                if self.break_requested:
                    return out
                continue
            out.extend(self.token_to_tokens(token, env))
            i += 1
        return out

    def collect_macro(self, tokens: list[Token], start: int) -> int:
        i = start + 1
        if i >= len(tokens) or tokens[i].kind != "IDENT":
            self.warn("malformed #macro", tokens[start])
            return i
        name = tokens[i].value
        i += 1
        params: list[str] = []
        if i < len(tokens) and tokens[i].value == "(":
            args, i = self.read_call_arguments(tokens, i)
            params = [part[0].value for part in args if len(part) == 1 and part[0].kind == "IDENT"]
        body_start = i
        depth = 0
        while i < len(tokens):
            if tokens[i].is_ident("#macro", "#for", "#while", "#if", "#switch"):
                depth += 1
            elif tokens[i].is_ident("#end"):
                if depth == 0:
                    self.macros[name] = PovMacro(name, params, tokens[body_start:i])
                    return i + 1
                depth -= 1
            i += 1
        self.warn(f"macro '{name}' was not closed", tokens[start])
        return i

    def process_declaration(
        self,
        tokens: list[Token],
        start: int,
        env: dict[str, PovValue],
        emit: bool,
    ) -> tuple[int, list[Token]]:
        i = start + 1
        if i >= len(tokens) or tokens[i].kind != "IDENT":
            return start + 1, []
        name_token = tokens[i]
        name = name_token.value
        i += 1
        if i < len(tokens) and tokens[i].value == "=":
            i += 1
        value_start = i
        if i < len(tokens) and tokens[i].is_ident("function"):
            end = self.read_function_declaration(tokens, i, name)
            return end, tokens[start:end] if emit else []
        if i < len(tokens) and tokens[i].is_ident("array"):
            end = self.read_array_declaration(tokens, i, env, name)
            return end, tokens[start:end] if emit else []
        if i < len(tokens) and tokens[i].kind == "IDENT" and i + 1 < len(tokens) and tokens[i + 1].value == "{":
            end = self.skip_named_block(tokens, i)
            if not emit:
                return end, []
            body, close_end = self.read_balanced_contents(tokens, i + 1, "{", "}")
            expanded_body = self.expand_tokens(body, env, emit_declarations=True)
            declaration = tokens[start : i + 2] + expanded_body + [tokens[close_end - 1]]
            if close_end < end and tokens[close_end].value == ";":
                declaration.append(tokens[close_end])
            return end, declaration
        end = self.find_statement_end(tokens, i)
        expr_tokens = tokens[value_start:end]
        try:
            env[name] = self.evaluate_declaration_value(expr_tokens, env)
            self.values[name] = env[name]
        except Exception:
            pass
        if end < len(tokens) and tokens[end].value == ";":
            end += 1
        return end, tokens[start:end] if emit else []

    def evaluate_declaration_value(self, tokens: list[Token], env: dict[str, PovValue]) -> PovValue:
        if tokens and tokens[0].is_ident("color", "colour"):
            tokens = tokens[1:]
        if not tokens:
            return 0.0
        if tokens and tokens[0].is_ident(*COLOR_VALUE_KEYWORDS):
            mode = tokens[0].value.lower()
            if mode.startswith("s"):
                mode = mode[1:]
            values = value_as_vector(self.evaluate_expression(tokens[1:], env))
            color = tuple(clamp(values[idx] if idx < len(values) else 0.0) for idx in range(3))
            if mode in {"rgbf", "rgbt"} and len(values) >= 4:
                return (*color, clamp(values[3]))
            if mode == "rgbft" and len(values) >= 5:
                return (*color, clamp(max(values[3], values[4])))
            return color
        return self.evaluate_expression(tokens, env)

    def evaluate_macro_argument(self, tokens: list[Token], env: dict[str, PovValue]) -> PovValue:
        if tokens and tokens[0].is_ident("color", "colour", *COLOR_VALUE_KEYWORDS):
            return self.evaluate_declaration_value(tokens, env)
        return self.evaluate_expression(tokens, env)

    def read_array_declaration(
        self,
        tokens: list[Token],
        start: int,
        env: dict[str, PovValue],
        name: str,
    ) -> int:
        i = start + 1
        if i < len(tokens) and tokens[i].value == "[":
            _, i = self.read_balanced_contents(tokens, i, "[", "]")
        values: list[Any] = []
        if i < len(tokens) and tokens[i].value == "{":
            body, i = self.read_balanced_contents(tokens, i, "{", "}")
            for part in split_top_level(body):
                if not part:
                    continue
                try:
                    values.append(self.evaluate_declaration_value(part, env))
                except Exception:
                    values.append(self.tokens_to_text(part, env))
        env[name] = PovArray(values)
        self.values[name] = env[name]
        if i < len(tokens) and tokens[i].value == ";":
            i += 1
        return i

    def read_function_declaration(self, tokens: list[Token], start: int, name: str) -> int:
        i = start + 1
        params: list[str] = []
        if i < len(tokens) and tokens[i].value == "(":
            args, i = self.read_call_arguments(tokens, i)
            params = [part[0].value for part in args if len(part) == 1 and part[0].kind == "IDENT"]
        if i < len(tokens) and tokens[i].value == "{":
            body, end = self.read_balanced_contents(tokens, i, "{", "}")
            self.functions[name] = PovFunction(params, body)
            self.functions[name.lower()] = self.functions[name]
            return end
        return i

    def expand_macro_call(
        self,
        name: str,
        arg_tokens: list[list[Token]],
        env: dict[str, PovValue],
        token: Token,
    ) -> list[Token]:
        macro = self.macros[name]
        local_env = dict(env)
        for param, raw_arg in zip(macro.params, arg_tokens):
            try:
                local_env[param] = self.evaluate_macro_argument(raw_arg, local_env)
            except Exception:
                if len(raw_arg) == 1 and raw_arg[0].kind == "IDENT":
                    local_env[param] = raw_arg[0].value
                else:
                    local_env[param] = self.tokens_to_text(raw_arg, local_env)
        self.expanded_calls += 1
        if self.expanded_calls > self.options.max_macro_expansions:
            if not self.macro_limit_warned:
                self.warn("macro expansion limit reached", token)
                self.macro_limit_warned = True
            return []
        return self.expand_tokens(macro.body, local_env, emit_declarations=False)

    def expand_while(self, tokens: list[Token], start: int, env: dict[str, PovValue]) -> tuple[int, list[Token]]:
        condition_tokens, body_start = self.read_parenthesized_after(tokens, start)
        body, _, end = self.read_control_body(tokens, body_start)
        out: list[Token] = []
        iterations = 0
        while self.evaluate_condition(condition_tokens, env, tokens[start]):
            out.extend(self.expand_tokens(body, env, emit_declarations=False))
            if self.break_requested:
                self.break_requested = False
                break
            iterations += 1
            if iterations > self.options.max_macro_iterations:
                self.warn("stopped #while after macro iteration limit", tokens[start])
                break
        return end, out

    def expand_for(self, tokens: list[Token], start: int, env: dict[str, PovValue]) -> tuple[int, list[Token]]:
        args, body_start = self.read_parenthesized_parts_after(tokens, start)
        body, _, end = self.read_control_body(tokens, body_start)
        if len(args) < 3 or not args[0] or args[0][0].kind != "IDENT":
            self.warn("malformed #for", tokens[start])
            return end, []
        name = args[0][0].value
        try:
            current = value_as_scalar(self.evaluate_expression(args[1], env))
            finish = value_as_scalar(self.evaluate_expression(args[2], env))
            step = value_as_scalar(self.evaluate_expression(args[3], env)) if len(args) >= 4 else 1.0
        except Exception as exc:
            self.warn(f"could not evaluate #for bounds: {exc}", tokens[start])
            return end, []
        if abs(step) < 1e-12:
            self.warn("ignored #for with zero step", tokens[start])
            return end, []
        out: list[Token] = []
        iterations = 0
        compare = (lambda a: a <= finish + 1e-10) if step > 0 else (lambda a: a >= finish - 1e-10)
        while compare(current):
            env[name] = current
            out.extend(self.expand_tokens(body, env, emit_declarations=False))
            if self.break_requested:
                self.break_requested = False
                break
            current += step
            iterations += 1
            if iterations > self.options.max_macro_iterations:
                self.warn("stopped #for after macro iteration limit", tokens[start])
                break
        return end, out

    def expand_if(self, tokens: list[Token], start: int, env: dict[str, PovValue]) -> tuple[int, list[Token]]:
        condition_tokens, body_start = self.read_parenthesized_after(tokens, start)
        full_body, _, end = self.read_control_body(tokens, body_start)

        branches: list[tuple[Optional[list[Token]], list[Token]]] = []
        current_condition: Optional[list[Token]] = condition_tokens
        current_body: list[Token] = []
        depth = 0
        i = 0
        while i < len(full_body):
            tok = full_body[i]
            if tok.is_ident():
                directive = tok.value.lower()
                if depth == 0 and directive == "#elseif":
                    branches.append((current_condition, current_body))
                    current_condition, i = self.read_parenthesized_after(full_body, i)
                    current_body = []
                    continue
                if depth == 0 and directive == "#else":
                    branches.append((current_condition, current_body))
                    current_condition = None
                    current_body = []
                    i += 1
                    continue
                if directive in {"#if", "#ifdef", "#ifndef", "#switch", "#while", "#for"}:
                    depth += 1
                elif directive == "#end" and depth > 0:
                    depth -= 1
            current_body.append(tok)
            i += 1
        branches.append((current_condition, current_body))

        body: list[Token] = []
        for branch_condition, branch_body in branches:
            if branch_condition is None or self.evaluate_condition(branch_condition, env, tokens[start]):
                body = branch_body
                break
        return end, self.expand_tokens(body, env, emit_declarations=False)

    def expand_switch(self, tokens: list[Token], start: int, env: dict[str, PovValue]) -> tuple[int, list[Token]]:
        selector_tokens, body_start = self.read_parenthesized_after(tokens, start)
        body, _, end = self.read_control_body(tokens, body_start)
        try:
            selector = value_as_scalar(self.evaluate_expression(selector_tokens, env))
        except Exception as exc:
            self.warn(f"could not evaluate #switch selector: {exc}", tokens[start])
            return end, []

        branches: list[tuple[str, list[Token], list[Token]]] = []
        current_kind = ""
        current_args: list[Token] = []
        current_body: list[Token] = []
        collecting = False
        skipping_after_break = False
        depth = 0
        i = 0

        def finish_branch() -> None:
            nonlocal current_kind, current_args, current_body, collecting, skipping_after_break
            if collecting:
                branches.append((current_kind, current_args, current_body))
            current_kind = ""
            current_args = []
            current_body = []
            collecting = False
            skipping_after_break = False

        while i < len(body):
            token = body[i]
            if depth == 0 and token.is_ident("#case", "#range", "#else"):
                finish_branch()
                if token.is_ident("#else"):
                    current_kind = "else"
                    current_args = []
                    i += 1
                else:
                    current_kind = token.value.lower()
                    current_args, i = self.read_parenthesized_after(body, i)
                collecting = True
                continue
            if token.is_ident("#for", "#while", "#if", "#switch"):
                depth += 1
            elif token.is_ident("#end"):
                depth = max(0, depth - 1)
            if collecting and depth == 0 and token.is_ident("#break"):
                skipping_after_break = True
                i += 1
                continue
            if collecting and not skipping_after_break:
                current_body.append(token)
            i += 1
        finish_branch()

        selected: Optional[list[Token]] = None
        fallback: Optional[list[Token]] = None
        for kind, args, branch_body in branches:
            if kind == "else":
                fallback = branch_body
                continue
            try:
                if kind == "#case" and abs(selector - value_as_scalar(self.evaluate_expression(args, env))) <= 1e-10:
                    selected = branch_body
                    break
                if kind == "#range":
                    parts = split_top_level(args)
                    if len(parts) >= 2:
                        low = value_as_scalar(self.evaluate_expression(parts[0], env))
                        high = value_as_scalar(self.evaluate_expression(parts[1], env))
                        if min(low, high) - 1e-10 <= selector <= max(low, high) + 1e-10:
                            selected = branch_body
                            break
            except Exception as exc:
                self.warn(f"could not evaluate switch branch: {exc}", tokens[start])
        expanded = self.expand_tokens(selected if selected is not None else (fallback or []), env, emit_declarations=False)
        if self.break_requested:
            self.break_requested = False
        return end, expanded

    def expand_ifdef(
        self,
        tokens: list[Token],
        start: int,
        env: dict[str, PovValue],
        invert: bool,
    ) -> tuple[int, list[Token]]:
        condition_tokens, body_start = self.read_parenthesized_after(tokens, start)
        true_body, false_body, end = self.read_control_body(tokens, body_start, split_else=True)
        name = condition_tokens[0].value if len(condition_tokens) == 1 and condition_tokens[0].kind == "IDENT" else ""
        defined = name in env or name.lower() in env or name in self.macros or name in self.functions or name.lower() in self.functions
        body = true_body if defined != invert else false_body
        return end, self.expand_tokens(body, env, emit_declarations=False)

    def evaluate_expression(self, tokens: list[Token], env: dict[str, PovValue]) -> PovValue:
        try:
            return expression_from_tokens(tokens, env, self.functions)
        except Exception:
            expanded = self.expand_tokens(tokens, env, emit_declarations=False)
            return expression_from_tokens(expanded, env, self.functions)

    def evaluate_condition(self, tokens: list[Token], env: dict[str, PovValue], token: Token) -> bool:
        try:
            return condition_from_tokens(tokens, env, self.functions)
        except Exception:
            try:
                expanded = self.expand_tokens(tokens, env, emit_declarations=False)
                return condition_from_tokens(expanded, env, self.functions)
            except Exception as exc:
                self.warn(f"could not evaluate preprocessor condition: {exc}", token)
                return False

    def read_call_arguments(self, tokens: list[Token], open_index: int) -> tuple[list[list[Token]], int]:
        body, end = self.read_balanced_contents(tokens, open_index, "(", ")")
        return split_top_level(body), end

    def read_parenthesized_after(self, tokens: list[Token], start: int) -> tuple[list[Token], int]:
        i = start + 1
        if i < len(tokens) and tokens[i].value == "(":
            return self.read_balanced_contents(tokens, i, "(", ")")
        return [], i

    def read_parenthesized_parts_after(self, tokens: list[Token], start: int) -> tuple[list[list[Token]], int]:
        body, end = self.read_parenthesized_after(tokens, start)
        return split_top_level(body), end

    def read_balanced_contents(
        self,
        tokens: list[Token],
        open_index: int,
        open_symbol: str,
        close_symbol: str,
    ) -> tuple[list[Token], int]:
        i = open_index + 1
        depth = 1
        body: list[Token] = []
        while i < len(tokens):
            token = tokens[i]
            if token.kind == "SYMBOL" and token.value == open_symbol:
                depth += 1
            elif token.kind == "SYMBOL" and token.value == close_symbol:
                depth -= 1
                if depth == 0:
                    return body, i + 1
            body.append(token)
            i += 1
        return body, i

    def read_control_body(
        self,
        tokens: list[Token],
        start: int,
        split_else: bool = False,
    ) -> tuple[list[Token], list[Token], int]:
        i = start
        depth = 0
        true_body: list[Token] = []
        false_body: list[Token] = []
        target = true_body
        while i < len(tokens):
            token = tokens[i]
            if token.is_ident("#for", "#while", "#if", "#switch"):
                depth += 1
            elif token.is_ident("#end"):
                if depth == 0:
                    return true_body, false_body, i + 1
                depth -= 1
            elif split_else and token.is_ident("#else") and depth == 0:
                target = false_body
                i += 1
                continue
            target.append(token)
            i += 1
        return true_body, false_body, i

    def skip_named_block(self, tokens: list[Token], start: int) -> int:
        i = start
        if i + 1 < len(tokens) and tokens[i + 1].value == "{":
            _, i = self.read_balanced_contents(tokens, i + 1, "{", "}")
        else:
            i += 1
        if i < len(tokens) and tokens[i].value == ";":
            i += 1
        return i

    def skip_array_declaration(self, tokens: list[Token], start: int) -> int:
        i = start + 1
        if i < len(tokens) and tokens[i].value == "[":
            _, i = self.read_balanced_contents(tokens, i, "[", "]")
        if i < len(tokens) and tokens[i].value == "{":
            _, i = self.read_balanced_contents(tokens, i, "{", "}")
        if i < len(tokens) and tokens[i].value == ";":
            i += 1
        return i

    def find_statement_end(self, tokens: list[Token], start: int) -> int:
        i = start
        paren = angle = brace = bracket = 0
        while i < len(tokens):
            token = tokens[i]
            if token.kind == "SYMBOL":
                if token.value == "(":
                    paren += 1
                elif token.value == ")":
                    paren = max(0, paren - 1)
                elif token.value == "<":
                    angle += 1
                elif token.value == ">":
                    angle = max(0, angle - 1)
                elif token.value == "{":
                    brace += 1
                elif token.value == "}":
                    if brace == 0:
                        return i
                    brace -= 1
                elif token.value == "[":
                    bracket += 1
                elif token.value == "]":
                    bracket = max(0, bracket - 1)
                elif token.value == ";" and not (paren or angle or brace or bracket):
                    return i
            i += 1
        return i

    def token_to_text(self, token: Token, env: dict[str, PovValue]) -> str:
        if token.kind == "STRING":
            return '"' + escape_vrml_string(token.value) + '"'
        if token.kind == "IDENT":
            try:
                value = ExpressionEvaluator([token, Token("EOF", "", 0, 0)], 0, env, self.functions).parse_expression()
                if isinstance(value, (PovArray, PovRandomStream)):
                    return token.value
                return value_to_pov(value)
            except Exception:
                return token.value
        return token.value

    def direct_token(self, token: Token, raw_text: str) -> Token:
        return Token(token.kind, token.value, token.line, token.col, raw_text=raw_text)

    def ident_may_resolve(self, name: str, env: dict[str, PovValue]) -> bool:
        if "." in name:
            base, _ = name.split(".", 1)
            return base in env or base.lower() in env
        low = name.lower()
        return name in env or low in env

    def token_to_tokens(self, token: Token, env: dict[str, PovValue]) -> list[Token]:
        if token.kind == "NUMBER" or token.kind == "SYMBOL":
            return [self.direct_token(token, token.value)]
        if token.kind == "STRING":
            return [self.direct_token(token, '"' + escape_vrml_string(token.value) + '"')]
        if token.kind == "IDENT":
            if not self.ident_may_resolve(token.value, env):
                return [self.direct_token(token, token.value)]
            try:
                value = ExpressionEvaluator([token, Token("EOF", "", 0, 0)], 0, env, self.functions).parse_expression()
                if isinstance(value, (PovArray, PovRandomStream)):
                    return [self.direct_token(token, token.value)]
                text = value_to_pov(value)
                if text == token.value:
                    return [self.direct_token(token, token.value)]
            except Exception:
                return [self.direct_token(token, token.value)]
        else:
            text = self.token_to_text(token, env)
        generated = Tokenizer(text).tokenize()
        out: list[Token] = []
        for index, generated_token in enumerate(generated):
            if generated_token.kind == "EOF":
                continue
            line = token.line + generated_token.line - 1
            col = token.col + generated_token.col - 1 if generated_token.line == 1 else generated_token.col
            raw_text = text if index == 0 else ""
            out.append(Token(generated_token.kind, generated_token.value, line, col, raw_text=raw_text))
        return out

    def tokens_to_text(self, tokens: list[Token], env: dict[str, PovValue]) -> str:
        return " ".join(self.token_to_text(token, env) for token in tokens)

    def raw_token_to_text(self, token: Token) -> str:
        if token.raw_text is not None:
            return token.raw_text
        if token.kind == "STRING":
            return '"' + escape_vrml_string(token.value) + '"'
        return token.value

    def tokens_to_raw_text(self, tokens: list[Token]) -> str:
        return " ".join(part for token in tokens if (part := self.raw_token_to_text(token)))


class PovParser:
    def __init__(
        self,
        text: str | list[Token],
        source_name: str = "<memory>",
        clock: float = 0.0,
        options: Optional[ConvertOptions] = None,
    ) -> None:
        if isinstance(text, list):
            self.tokens = list(text)
            if not self.tokens or self.tokens[-1].kind != "EOF":
                last = self.tokens[-1] if self.tokens else Token("EOF", "", 1, 1)
                self.tokens.append(Token("EOF", "", last.line, last.col))
        else:
            self.tokens = Tokenizer(text).tokenize()
        self.i = 0
        self.options = options or ConvertOptions()
        self.source_name = source_name
        self.scene = Scene()
        self.warnings: list[str] = []
        self.objects: dict[str, Node] = {}
        self.materials: dict[str, Material] = {}
        self.normals: dict[str, NormalPattern] = {}
        self.interiors: dict[str, InteriorSettings] = {}
        self.transforms: dict[str, list[TransformOp]] = {}
        self.arrays: dict[str, PovArray] = {}
        self.symbols: dict[str, PovValue] = {}
        self.functions: dict[str, PovFunction] = {}
        self.numbers: dict[str, float] = {
            "pi": math.pi,
            "clock": clock,
            "image_width": POV_RENDER_IMAGE_WIDTH,
            "image_height": POV_RENDER_IMAGE_HEIGHT,
        }
        self.vectors: dict[str, tuple[float, ...]] = {name: vec for name, vec in VECTOR_NAMES.items()}
        self.colors: dict[str, ColorEntry] = dict(COLOR_NAMES)

    def parse(self) -> Scene:
        while not self.at_end():
            if self.peek().is_ident("#declare", "#local"):
                self.parse_declare()
                continue
            start = self.i
            node = self.parse_statement()
            if node is not None:
                self.scene.nodes.append(node)
            elif not self.at_end() and self.i == start:
                self.advance()
        return self.scene

    def peek(self, offset: int = 0) -> Token:
        idx = min(self.i + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def previous(self) -> Token:
        return self.tokens[max(0, self.i - 1)]

    def at_end(self) -> bool:
        return self.peek().kind == "EOF"

    def advance(self) -> Token:
        token = self.peek()
        if not self.at_end():
            self.i += 1
        return token

    def warn(self, message: str, token: Optional[Token] = None) -> None:
        token = token or self.peek()
        self.warnings.append(f"{self.source_name}:{token.line}:{token.col}: {message}")

    def match_symbol(self, value: str) -> bool:
        if self.peek().kind == "SYMBOL" and self.peek().value == value:
            self.advance()
            return True
        return False

    def expect_symbol(self, value: str) -> bool:
        if self.match_symbol(value):
            return True
        self.warn(f"expected '{value}', found '{self.peek().value or self.peek().kind}'")
        return False

    def match_ident(self, *names: str) -> bool:
        if self.peek().is_ident(*names):
            self.advance()
            return True
        return False

    def consume_commas(self) -> None:
        while self.match_symbol(",") or self.match_symbol(";"):
            pass

    def color_starts_here(self, allow_named: bool = True) -> bool:
        token = self.peek()
        if token.is_ident(*COLOR_START_KEYWORDS):
            return True
        if token.kind == "SYMBOL" and token.value == "<":
            return True
        if not allow_named or token.kind != "IDENT":
            return False
        key = token.value.lower()
        if named_color(self.colors, token.value) is not None:
            return True
        if token.value in self.vectors and len(self.vectors[token.value]) >= 3:
            return True
        if key in self.vectors and len(self.vectors[key]) >= 3:
            return True
        value = self.symbols.get(token.value, self.symbols.get(key))
        return isinstance(value, tuple) and len(value) >= 3

    def parse_statement(self) -> Optional[Node]:
        token = self.peek()
        if token.kind != "IDENT":
            return None
        keyword = token.value.lower()
        if keyword == "#include":
            self.advance()
            if self.peek().kind == "STRING":
                include_name = self.advance().value
                if include_name.lower() not in KNOWN_INCLUDE_FILES:
                    self.warn(f"ignored #include \"{include_name}\"; use #declare objects directly for conversion", token)
            return None
        if keyword in {"#version", "#default"}:
            self.advance()
            self.skip_possible_block()
            return None
        if keyword == "sphere":
            return self.parse_sphere()
        if keyword == "box":
            return self.parse_box()
        if keyword == "cylinder":
            return self.parse_cylinder()
        if keyword == "cone":
            return self.parse_cone()
        if keyword == "torus":
            return self.parse_torus()
        if keyword in {"triangle", "smooth_triangle"}:
            return self.parse_triangle(keyword)
        if keyword == "disc":
            return self.parse_disc()
        if keyword == "prism":
            return self.parse_prism()
        if keyword == "sphere_sweep":
            return self.parse_sphere_sweep()
        if keyword == "superellipsoid":
            return self.parse_superellipsoid()
        if keyword == "blob":
            return self.parse_blob()
        if keyword == "polygon":
            return self.parse_polygon()
        if keyword in {"isosurface", "julia_fractal", "height_field", "text"}:
            return self.parse_placeholder(keyword)
        if keyword == "mesh":
            return self.parse_mesh()
        if keyword == "mesh2":
            return self.parse_mesh2()
        if keyword == "plane":
            return self.parse_plane()
        if keyword in {"union", "merge", "difference", "intersection"}:
            return self.parse_group(keyword)
        if keyword == "object":
            return self.parse_object()
        if keyword == "camera":
            self.parse_camera()
            return None
        if keyword == "light_source":
            self.parse_light()
            return None
        if keyword == "background":
            self.parse_background()
            return None
        if keyword == "fog":
            self.parse_fog()
            return None
        if keyword == "global_settings":
            self.parse_global_settings()
            return None
        if keyword == "sky_sphere":
            self.parse_sky_sphere()
            return None
        if self.peek(1).kind == "SYMBOL" and self.peek(1).value == "{":
            self.warn(f"ignored unsupported block '{token.value}'", token)
            self.advance()
            self.skip_possible_block()
            return None
        return None

    def parse_global_settings(self) -> None:
        self.advance()
        self.expect_symbol("{")
        while not self.at_end() and not self.match_symbol("}"):
            if self.match_ident("ambient_light"):
                if self.color_starts_here(allow_named=False):
                    color, _ = self.parse_color_expression()
                    self.scene.lighting.ambient_light = color
                else:
                    self.scene.lighting.ambient_light = tuple(clamp(c) for c in self.parse_vec3())  # type: ignore[assignment]
            elif self.peek().is_ident("radiosity"):
                self.parse_radiosity_settings()
            else:
                self.skip_one_or_block()
            self.consume_commas()

    def parse_radiosity_settings(self) -> None:
        self.advance()
        self.scene.lighting.radiosity_enabled = True
        self.expect_symbol("{")
        while not self.at_end() and not self.match_symbol("}"):
            if self.match_ident("brightness"):
                self.scene.lighting.radiosity_brightness = max(0.0, self.parse_number(default=1.0))
            else:
                self.skip_one_or_block()
            self.consume_commas()

    def parse_declare(self) -> None:
        directive = self.advance()
        name_token = self.peek()
        if name_token.kind != "IDENT":
            self.warn(f"{directive.value} needs a name", directive)
            self.skip_to_statement_end()
            return
        name = self.advance().value
        self.match_symbol("=")
        next_token = self.peek()
        if next_token.is_ident("function"):
            self.functions[name] = self.parse_function()
            self.functions[name.lower()] = self.functions[name]
        elif next_token.is_ident("transform"):
            self.transforms[name] = self.parse_transform_block()
        elif next_token.is_ident("texture"):
            self.materials[name] = self.parse_texture()
        elif next_token.is_ident("material"):
            self.materials[name] = self.parse_material()
        elif next_token.is_ident("pigment"):
            self.materials[name] = self.parse_pigment()
        elif next_token.is_ident("finish"):
            mat = Material()
            self.parse_finish_into(mat)
            self.materials[name] = mat
        elif next_token.is_ident("array"):
            self.arrays[name] = self.parse_array_initializer()
        elif next_token.is_ident("normal"):
            mat = Material()
            self.parse_normal_into(mat)
            if mat.normal_pattern is not None:
                self.normals[name] = mat.normal_pattern
        elif next_token.is_ident("interior"):
            self.interiors[name] = self.parse_interior()
        elif next_token.is_ident(*COLOR_START_KEYWORDS):
            color, transparency = self.parse_color_expression()
            add_color(self.colors, name, color, transparency or 0.0)
        elif next_token.kind == "IDENT" and next_token.value.lower() in SHAPE_KEYWORDS:
            node = self.parse_statement()
            if node:
                self.objects[name] = node
        else:
            mark = self.i
            try:
                value = self.parse_value()
                if isinstance(value, tuple):
                    self.vectors[name] = tuple(float(v) for v in value)
                    if len(value) >= 3:
                        add_color(
                            self.colors,
                            name,
                            tuple(clamp(float(value[idx])) for idx in range(3)),  # type: ignore[arg-type]
                            clamp(float(value[3])) if len(value) >= 4 else 0.0,
                        )
                elif isinstance(value, str):
                    raise ValueError(value)
                elif isinstance(value, PovRandomStream):
                    self.symbols[name] = value
                elif isinstance(value, PovArray):
                    self.arrays[name] = value
                else:
                    self.numbers[name] = float(value)
            except Exception:
                self.i = mark
                node = self.parse_statement()
                if node:
                    self.objects[name] = node
                else:
                    self.warn(f"ignored unsupported declaration '{name}'", name_token)
                    self.skip_to_statement_end()
        self.match_symbol(";")

    def parse_function(self) -> PovFunction:
        self.advance()
        params: list[str] = []
        if self.match_symbol("("):
            while not self.at_end() and not self.match_symbol(")"):
                if self.peek().kind == "IDENT":
                    params.append(self.advance().value)
                self.consume_commas()
        body: list[Token] = []
        if self.match_symbol("{"):
            depth = 1
            while not self.at_end() and depth:
                token = self.advance()
                if token.kind == "SYMBOL" and token.value == "{":
                    depth += 1
                elif token.kind == "SYMBOL" and token.value == "}":
                    depth -= 1
                    if depth == 0:
                        break
                body.append(token)
        return PovFunction(params, body)

    def parse_sphere(self) -> Node:
        self.advance()
        self.expect_symbol("{")
        center = self.parse_vec3()
        self.consume_commas()
        radius = self.parse_number(default=1.0)
        node = Node("sphere", {"radius": max(0.0, radius)})
        node.ops.append(TransformOp.translate(center))
        self.parse_modifiers_until_end(node)
        return node

    def parse_box(self) -> Node:
        self.advance()
        self.expect_symbol("{")
        p1 = self.parse_vec3()
        self.consume_commas()
        p2 = self.parse_vec3()
        center = v_mul(v_add(p1, p2), 0.5)
        size = (abs(p2[0] - p1[0]), abs(p2[1] - p1[1]), abs(p2[2] - p1[2]))
        mins = (min(p1[0], p2[0]), min(p1[1], p2[1]), min(p1[2], p2[2]))
        maxs = (max(p1[0], p2[0]), max(p1[1], p2[1]), max(p1[2], p2[2]))
        node = Node("box", {"size": size, "min": mins, "max": maxs})
        node.ops.append(TransformOp.translate(center))
        self.parse_modifiers_until_end(node)
        return node

    def parse_cylinder(self) -> Node:
        self.advance()
        self.expect_symbol("{")
        p1 = self.parse_vec3()
        self.consume_commas()
        p2 = self.parse_vec3()
        self.consume_commas()
        radius = max(0.0, self.parse_number(default=1.0))
        direction = v_sub(p2, p1)
        height = v_len(direction)
        axis, angle = axis_angle_between((0.0, 1.0, 0.0), direction)
        node = Node("cylinder", {"radius": radius, "height": height, "open": False, "p1": p1, "p2": p2})
        if angle:
            node.ops.append(TransformOp.rotate(axis, angle))
        node.ops.append(TransformOp.translate(v_mul(v_add(p1, p2), 0.5)))
        self.parse_modifiers_until_end(node)
        return node

    def parse_cone(self) -> Node:
        self.advance()
        self.expect_symbol("{")
        p1 = self.parse_vec3()
        self.consume_commas()
        r1 = max(0.0, self.parse_number(default=1.0))
        self.consume_commas()
        p2 = self.parse_vec3()
        self.consume_commas()
        r2 = max(0.0, self.parse_number(default=0.0))
        direction = v_sub(p2, p1)
        height = v_len(direction)
        axis, angle = axis_angle_between((0.0, 1.0, 0.0), direction)
        node = Node("cone", {"height": height, "r1": r1, "r2": r2, "open": False})
        if angle:
            node.ops.append(TransformOp.rotate(axis, angle))
        node.ops.append(TransformOp.translate(v_mul(v_add(p1, p2), 0.5)))
        self.parse_modifiers_until_end(node)
        return node

    def parse_torus(self) -> Node:
        self.advance()
        self.expect_symbol("{")
        major = max(0.0, self.parse_number(default=1.0))
        self.consume_commas()
        minor = max(0.0, self.parse_number(default=0.25))
        node = Node("torus", {"major": major, "minor": minor})
        self.parse_modifiers_until_end(node)
        return node

    def parse_triangle(self, keyword: str) -> Node:
        self.advance()
        self.expect_symbol("{")
        if keyword == "smooth_triangle":
            p1 = self.parse_vec3()
            self.consume_commas()
            self.parse_vec3()
            self.consume_commas()
            p2 = self.parse_vec3()
            self.consume_commas()
            self.parse_vec3()
            self.consume_commas()
            p3 = self.parse_vec3()
            self.consume_commas()
            self.parse_vec3()
        else:
            p1 = self.parse_vec3()
            self.consume_commas()
            p2 = self.parse_vec3()
            self.consume_commas()
            p3 = self.parse_vec3()
        node = Node("indexed_faces", {"vertices": [p1, p2, p3], "faces": [(0, 1, 2)]})
        self.parse_modifiers_until_end(node)
        return node

    def parse_disc(self) -> Node:
        self.advance()
        self.expect_symbol("{")
        center = self.parse_vec3()
        self.consume_commas()
        normal = v_norm(self.parse_vec3(default=(0.0, 1.0, 0.0)))
        self.consume_commas()
        radius = max(0.0, self.parse_number(default=1.0))
        inner_radius = 0.0
        self.consume_commas()
        if self.peek().kind == "NUMBER" or (
            self.peek().kind == "IDENT" and self.number_value(self.peek().value) is not None
        ):
            inner_radius = max(0.0, self.parse_number(default=0.0))
        vertices, faces = make_disc_mesh(center, normal, radius, inner_radius, 64)
        node = Node("indexed_faces", {"vertices": vertices, "faces": faces})
        self.parse_modifiers_until_end(node)
        return node

    def parse_prism(self) -> Node:
        start = self.advance()
        self.expect_symbol("{")
        sweep_type = "linear_sweep"
        spline_type = "linear_spline"
        while self.peek().is_ident("linear_sweep", "conic_sweep", "linear_spline", "quadratic_spline", "cubic_spline", "bezier_spline"):
            value = self.advance().value.lower()
            if value.endswith("_sweep"):
                sweep_type = value
            else:
                spline_type = value
            self.consume_commas()

        height1 = self.parse_number(default=0.0)
        self.consume_commas()
        height2 = self.parse_number(default=1.0)
        self.consume_commas()
        point_count = max(0, int(round(self.parse_number(default=0.0))))
        self.consume_commas()

        points: list[tuple[float, float]] = []
        for _ in range(point_count):
            values = self.parse_vector_any(default=(0.0, 0.0))
            if len(values) >= 2:
                points.append((float(values[0]), float(values[1])))
            self.consume_commas()

        if sweep_type != "linear_sweep":
            self.warn(f"approximated unsupported prism sweep '{sweep_type}' as linear_sweep", start)
        if spline_type != "linear_spline":
            self.warn(f"approximated unsupported prism spline '{spline_type}' as linear_spline", start)
        if point_count and len(points) != point_count:
            self.warn(f"prism declared {point_count} points, parsed {len(points)}", start)

        node = Node("prism", {"height1": height1, "height2": height2, "points": points, "open": False})
        self.parse_modifiers_until_end(node)
        return node

    def parse_sphere_sweep(self) -> Node:
        start = self.advance()
        self.expect_symbol("{")
        if self.peek().is_ident(
            "linear_spline",
            "b_spline",
            "cubic_spline",
            "natural_spline",
            "quadratic_spline",
            "bezier_spline",
        ):
            self.advance()
            self.consume_commas()
        point_count = max(0, int(round(self.parse_number(default=0.0))))
        self.consume_commas()
        points: list[Vec3] = []
        radii: list[float] = []
        for _ in range(point_count):
            if self.peek().kind == "SYMBOL" and self.peek().value == "}":
                break
            points.append(self.parse_vec3())
            self.consume_commas()
            radii.append(max(0.0, self.parse_number(default=0.1)))
            self.consume_commas()
        if point_count and len(points) != point_count:
            self.warn(f"sphere_sweep declared {point_count} points, parsed {len(points)}", start)
        vertices, faces = make_sphere_sweep_mesh(points, radii, 12)
        node = Node("indexed_faces", {"vertices": vertices, "faces": faces})
        self.parse_modifiers_until_end(node)
        return node

    def parse_superellipsoid(self) -> Node:
        self.advance()
        self.expect_symbol("{")
        exponents = self.parse_vector_any(default=(1.0, 1.0))
        e1 = float(exponents[0]) if len(exponents) >= 1 else 1.0
        e2 = float(exponents[1]) if len(exponents) >= 2 else e1
        vertices, faces = make_superellipsoid_mesh(e1, e2, 28, 14)
        node = Node("indexed_faces", {"vertices": vertices, "faces": faces})
        self.parse_modifiers_until_end(node)
        return node

    def parse_blob(self) -> Node:
        self.advance()
        self.expect_symbol("{")
        node = Node("group", {"source": "blob"})
        while not self.at_end() and not self.match_symbol("}"):
            if self.match_ident("threshold"):
                self.parse_number(default=0.0)
            elif self.peek().is_ident("sphere", "cylinder"):
                child = self.parse_statement()
                if child is not None:
                    node.children.append(child)
            elif self.parse_modifier(node):
                pass
            else:
                self.skip_one_or_block()
            self.consume_commas()
        if not node.children:
            node.children.append(Node("sphere", {"radius": 0.5}))
        return node

    def parse_polygon(self) -> Node:
        start = self.advance()
        self.expect_symbol("{")
        point_count = max(0, int(round(self.parse_number(default=0.0))))
        self.consume_commas()
        points: list[tuple[float, float]] = []
        for _ in range(point_count):
            values = self.parse_vector_any(default=(0.0, 0.0))
            if len(values) >= 2:
                points.append((float(values[0]), float(values[1])))
            self.consume_commas()
        if point_count and len(points) != point_count:
            self.warn(f"polygon declared {point_count} points, parsed {len(points)}", start)
        vertices, faces = make_polygon_mesh(points)
        node = Node("indexed_faces", {"vertices": vertices, "faces": faces})
        self.parse_modifiers_until_end(node)
        return node

    def parse_placeholder(self, keyword: str) -> Node:
        self.advance()
        self.expect_symbol("{")
        size = {
            "height_field": (2.0, 0.12, 2.0),
            "text": (2.0, 0.35, 0.12),
            "julia_fractal": (1.0, 1.0, 1.0),
            "isosurface": (1.0, 1.0, 1.0),
        }.get(keyword, (1.0, 1.0, 1.0))
        node = Node(
            "box",
            {
                "size": size,
                "min": (-size[0] / 2.0, -size[1] / 2.0, -size[2] / 2.0),
                "max": (size[0] / 2.0, size[1] / 2.0, size[2] / 2.0),
                "source": keyword,
            },
        )
        while not self.at_end() and not self.match_symbol("}"):
            if self.parse_modifier(node):
                self.consume_commas()
                continue
            self.skip_one_or_block()
            self.consume_commas()
        return node

    def parse_mesh(self) -> Node:
        self.advance()
        self.expect_symbol("{")
        node = Node("group")
        vertices: list[Vec3] = []
        faces: list[tuple[int, int, int]] = []

        def flush_faces() -> None:
            nonlocal vertices, faces
            if vertices and faces:
                node.children.append(Node("indexed_faces", {"vertices": vertices, "faces": faces}))
            vertices = []
            faces = []

        while not self.at_end() and not self.match_symbol("}"):
            if self.peek().is_ident("#declare", "#local"):
                self.parse_declare()
                continue
            if self.peek().is_ident("triangle", "smooth_triangle"):
                child = self.parse_triangle(self.peek().value.lower())
                if child.material is None and not child.ops and not child.no_shadow:
                    offset = len(vertices)
                    child_vertices = child.params.get("vertices", [])
                    child_faces = child.params.get("faces", [])
                    vertices.extend(child_vertices)
                    for face in child_faces:
                        faces.append(tuple(offset + idx for idx in face))
                else:
                    flush_faces()
                    node.children.append(child)
                continue
            if self.match_ident("inside_vector"):
                self.parse_vec3(default=(0.0, 1.0, 0.0))
                self.consume_commas()
                continue
            if self.parse_modifier(node):
                continue
            self.warn(f"ignored unsupported mesh item '{self.peek().value}'", self.peek())
            self.skip_one_or_block()
        flush_faces()
        return node

    def parse_mesh2(self) -> Node:
        start = self.advance()
        self.expect_symbol("{")
        vertices: list[Vec3] = []
        faces: list[tuple[int, int, int]] = []
        uvs: list[tuple[float, float]] = []
        uv_faces: list[tuple[int, int, int]] = []
        node = Node("indexed_faces")
        while not self.at_end() and not self.match_symbol("}"):
            if self.peek().is_ident("vertex_vectors"):
                vertices = self.parse_mesh2_vectors()
                continue
            if self.peek().is_ident("uv_vectors"):
                uvs = self.parse_mesh2_uv_vectors()
                continue
            if self.peek().is_ident("face_indices"):
                faces = self.parse_mesh2_faces()
                continue
            if self.peek().is_ident("uv_indices"):
                uv_faces = self.parse_mesh2_faces()
                continue
            if self.parse_modifier(node):
                continue
            self.skip_one_or_block()
        if not vertices or not faces:
            self.warn("mesh2 had no usable vertex_vectors/face_indices", start)
        node.params = {"vertices": vertices, "faces": faces}
        if uvs:
            node.params["uvs"] = uvs
        if uv_faces:
            node.params["uv_faces"] = uv_faces
        return node

    def parse_mesh2_vectors(self) -> list[Vec3]:
        self.advance()
        self.expect_symbol("{")
        count = max(0, int(self.parse_number(default=0.0)))
        self.consume_commas()
        vectors: list[Vec3] = []
        while not self.at_end() and not self.match_symbol("}"):
            if self.peek().kind == "SYMBOL" and self.peek().value == "<":
                vectors.append(self.parse_vec3())
                self.consume_commas()
                continue
            self.skip_one_or_block()
        if count and count != len(vectors):
            self.warn(f"mesh2 vertex_vectors declared {count}, parsed {len(vectors)}")
        return vectors

    def parse_mesh2_uv_vectors(self) -> list[tuple[float, float]]:
        self.advance()
        self.expect_symbol("{")
        count = max(0, int(self.parse_number(default=0.0)))
        self.consume_commas()
        vectors: list[tuple[float, float]] = []
        while not self.at_end() and not self.match_symbol("}"):
            if self.peek().kind == "SYMBOL" and self.peek().value == "<":
                values = self.parse_vector_any()
                if len(values) >= 2:
                    vectors.append((float(values[0]), float(values[1])))
                self.consume_commas()
                continue
            self.skip_one_or_block()
        if count and count != len(vectors):
            self.warn(f"mesh2 uv_vectors declared {count}, parsed {len(vectors)}")
        return vectors

    def parse_mesh2_faces(self) -> list[tuple[int, int, int]]:
        self.advance()
        self.expect_symbol("{")
        count = max(0, int(self.parse_number(default=0.0)))
        self.consume_commas()
        faces: list[tuple[int, int, int]] = []
        while not self.at_end() and not self.match_symbol("}"):
            if self.peek().kind == "SYMBOL" and self.peek().value == "<":
                values = self.parse_vector_any()
                if len(values) >= 3:
                    faces.append((int(values[0]), int(values[1]), int(values[2])))
                self.consume_commas()
                if self.peek().kind == "NUMBER":
                    self.advance()
                    self.consume_commas()
                continue
            self.skip_one_or_block()
        if count and count != len(faces):
            self.warn(f"mesh2 face_indices declared {count}, parsed {len(faces)}")
        return faces

    def parse_plane(self) -> Node:
        self.advance()
        self.expect_symbol("{")
        normal = self.parse_vec3()
        self.consume_commas()
        distance = self.parse_number(default=0.0)
        node = Node("plane", {"normal": normal, "distance": distance})
        self.parse_modifiers_until_end(node)
        return node

    def parse_group(self, keyword: str) -> Node:
        start = self.advance()
        self.expect_symbol("{")
        node = Node("group", {"source": keyword})
        while not self.at_end() and not self.match_symbol("}"):
            if self.peek().is_ident("#declare", "#local"):
                self.parse_declare()
                continue
            if self.parse_modifier(node):
                continue
            mark = self.i
            child = self.parse_statement()
            if child is not None:
                node.children.append(child)
                continue
            if self.i != mark:
                continue
            self.skip_one_or_block()
        if keyword == "difference":
            hollow = self.try_hollow_cylinder_difference(node)
            if hollow is not None:
                return hollow
            box_cutouts = self.try_axis_aligned_box_difference(node)
            if box_cutouts is not None:
                return box_cutouts
            positive = self.csg_positive_child_fallback(node)
            if positive is not None:
                self.warn(
                    f"VRML cannot represent CSG {keyword} exactly; kept positive geometry and omitted cutters",
                    start,
                )
                return positive
            self.warn(f"VRML cannot represent CSG {keyword}; converted children as a group", start)
        elif keyword == "intersection":
            box_planes = self.try_axis_aligned_box_plane_intersection(node)
            if box_planes is not None:
                return box_planes
            clipped = self.try_axis_aligned_cylinder_box_intersection(node)
            if clipped is not None:
                return clipped
            positive = self.csg_positive_child_fallback(node)
            if positive is not None:
                self.warn(
                    f"VRML cannot represent CSG {keyword} exactly; approximated it with bounded geometry",
                    start,
                )
                return positive
            self.warn(f"VRML cannot represent CSG {keyword}; converted children as a group", start)
        return node

    def try_hollow_cylinder_difference(self, node: Node) -> Optional[Node]:
        if len(node.children) != 2:
            return None
        outer, inner = node.children
        if outer.kind != "cylinder" or inner.kind != "cylinder":
            return None
        outer_p1 = outer.params.get("p1")
        outer_p2 = outer.params.get("p2")
        inner_p1 = inner.params.get("p1")
        inner_p2 = inner.params.get("p2")
        if not all(isinstance(p, tuple) and len(p) == 3 for p in [outer_p1, outer_p2, inner_p1, inner_p2]):
            return None
        outer_axis = v_sub(outer_p2, outer_p1)
        inner_axis = v_sub(inner_p2, inner_p1)
        if v_len(v_cross(v_norm(outer_axis), v_norm(inner_axis))) > 1e-5:
            return None
        outer_radius = float(outer.params.get("radius", 0.0))
        inner_radius = float(inner.params.get("radius", 0.0))
        if inner_radius <= 0.0 or outer_radius <= inner_radius:
            return None
        params: dict[str, Any] = {
            "outer_radius": outer_radius,
            "inner_radius": inner_radius,
            "height": float(outer.params.get("height", 1.0)),
            "open": False,
            "p1": outer_p1,
            "p2": outer_p2,
            "inner_p1": inner_p1,
            "inner_p2": inner_p2,
        }
        outer_info = node_axis_aligned_cylinder_info(outer)
        inner_info = node_axis_aligned_cylinder_info(inner)
        if outer_info is not None and inner_info is not None and int(outer_info["axis"]) == int(inner_info["axis"]):
            profile_axes = [axis for axis in range(3) if axis != int(outer_info["axis"])]
            if all(
                abs(float(outer_info["center"][axis]) - float(inner_info["center"][axis])) <= 1e-6
                for axis in profile_axes
            ):
                params.update(
                    {
                        "axis": int(outer_info["axis"]),
                        "center": outer_info["center"],
                        "min_axis": float(outer_info["min_axis"]),
                        "max_axis": float(outer_info["max_axis"]),
                        "inner_min_axis": float(inner_info["min_axis"]),
                        "inner_max_axis": float(inner_info["max_axis"]),
                    }
                )
        hollow = Node(
            "hollow_cylinder",
            params,
            material=node.material,
            no_shadow=node.no_shadow or outer.no_shadow,
        )
        hollow.ops = list(outer.ops) + list(node.ops)
        return hollow

    def try_axis_aligned_box_difference(self, node: Node) -> Optional[Node]:
        if not node.children:
            return None
        base = node.children[0]
        base_bounds = node_axis_aligned_box_bounds(base)
        if base_bounds is None:
            return None
        cutters: list[dict[str, Any]] = []
        for child in node.children[1:]:
            collect_axis_aligned_cutters(child, cutters)
        if not cutters:
            return None
        vertices, faces = make_axis_aligned_box_cutout_mesh(
            base_bounds[0],
            base_bounds[1],
            cutters,
            self.options.csg_cutout_circle_steps,
            self.options.max_csg_cutout_cells,
        )
        if not vertices or not faces:
            return None
        mesh = Node(
            "indexed_faces",
            {"vertices": vertices, "faces": faces},
            material=node.material or base.material,
            no_shadow=node.no_shadow or base.no_shadow,
        )
        mesh.ops = list(node.ops)
        return mesh

    def try_axis_aligned_box_plane_intersection(self, node: Node) -> Optional[Node]:
        box: Optional[Node] = None
        box_bounds: Optional[tuple[Vec3, Vec3]] = None
        planes: list[dict[str, Any]] = []
        no_shadow = node.no_shadow
        for child in node.children:
            child_box_bounds = node_axis_aligned_box_bounds(child)
            if child_box_bounds is not None:
                if box is not None:
                    return None
                box = child
                box_bounds = child_box_bounds
                no_shadow = no_shadow or child.no_shadow
                continue
            if child.kind == "plane" and not child.ops:
                normal = child.params.get("normal")
                distance = child.params.get("distance")
                if not is_vec3(normal) or not isinstance(distance, (int, float)):
                    return None
                planes.append({"normal": normal, "distance": float(distance)})
                no_shadow = no_shadow or child.no_shadow
                continue
            return None
        if box is None or box_bounds is None or not planes:
            return None
        vertices, faces = make_axis_aligned_box_plane_intersection_mesh(
            box_bounds[0],
            box_bounds[1],
            planes,
        )
        if not vertices or not faces:
            return None
        mesh = Node(
            "indexed_faces",
            {"vertices": vertices, "faces": faces},
            material=node.material or box.material,
            no_shadow=no_shadow,
        )
        mesh.ops = list(node.ops)
        return mesh

    def try_axis_aligned_cylinder_box_intersection(self, node: Node) -> Optional[Node]:
        if len(node.children) != 2:
            return None
        round_node: Optional[Node] = None
        round_info: Optional[dict[str, Any]] = None
        box: Optional[Node] = None
        for child in node.children:
            cylinder_info = node_axis_aligned_cylinder_info(child)
            hollow_info = node_axis_aligned_hollow_cylinder_info(child)
            if child.kind == "cylinder" and cylinder_info is not None:
                round_node = child
                round_info = cylinder_info
            elif child.kind == "hollow_cylinder" and hollow_info is not None:
                round_node = child
                round_info = hollow_info
            elif child.kind == "box" and node_axis_aligned_box_bounds(child) is not None:
                box = child
        if round_node is None or round_info is None or box is None:
            return None
        box_bounds = node_axis_aligned_box_bounds(box)
        if box_bounds is None:
            return None
        if round_info["kind"] == "hollow_cylinder":
            vertices, faces = make_axis_aligned_hollow_cylinder_box_intersection_mesh(
                round_info,
                box_bounds[0],
                box_bounds[1],
                48,
            )
        else:
            vertices, faces = make_axis_aligned_cylinder_box_intersection_mesh(
                round_info,
                box_bounds[0],
                box_bounds[1],
                48,
            )
        if not vertices or not faces:
            return None
        mesh = Node(
            "indexed_faces",
            {"vertices": vertices, "faces": faces},
            material=node.material or round_node.material or box.material,
            no_shadow=node.no_shadow or round_node.no_shadow or box.no_shadow,
        )
        mesh.ops = list(node.ops)
        return mesh

    def csg_positive_child_fallback(self, node: Node) -> Optional[Node]:
        if not node.children:
            return None
        candidates = [copy.deepcopy(child) for child in node.children]
        candidates.sort(key=lambda child: node_bounds_volume(child))
        chosen = candidates[0]
        if node.params.get("source") == "difference":
            chosen = copy.deepcopy(node.children[0])
        if node.material is not None:
            chosen.material = node.material
        chosen.no_shadow = chosen.no_shadow or node.no_shadow
        chosen.ops.extend(node.ops)
        return chosen

    def parse_object(self) -> Optional[Node]:
        start = self.advance()
        self.expect_symbol("{")
        name_token = self.peek()
        node: Optional[Node] = None
        if name_token.kind == "IDENT" and name_token.value.lower() in SHAPE_KEYWORDS:
            node = self.parse_statement()
        elif name_token.kind == "IDENT" and name_token.value.lower() in MODIFIER_KEYWORDS:
            pass
        elif name_token.kind == "IDENT":
            name = self.advance().value
            if name in self.objects:
                node = copy.deepcopy(self.objects[name])
            else:
                self.warn(f"object '{name}' was not declared", name_token)
        else:
            child = self.parse_statement()
            if child:
                node = child
        if node is None:
            node = Node("group")
        while not self.at_end() and not self.match_symbol("}"):
            if self.parse_modifier(node):
                continue
            self.skip_one_or_block()
        if not node.children and node.kind == "group":
            self.warn("empty object block ignored", start)
            return None
        return node

    def parse_camera(self) -> None:
        self.advance()
        self.expect_symbol("{")
        camera = Camera()
        while not self.at_end() and not self.match_symbol("}"):
            if self.match_ident("location"):
                camera.location = self.parse_vec3()
            elif self.match_ident("direction"):
                camera.direction = self.parse_vec3()
            elif self.match_ident("look_at"):
                camera.look_at = self.parse_vec3()
            elif self.match_ident("angle"):
                camera.angle_deg = self.parse_number(default=45.0)
            elif self.match_ident("right"):
                camera.right = self.parse_vec3(default=camera.right)
            elif self.match_ident("up"):
                camera.up = self.parse_vec3(default=camera.up)
            elif self.match_ident("sky"):
                camera.sky = self.parse_vec3(default=camera.sky)
            else:
                self.skip_one_or_block()
            self.consume_commas()
        self.scene.camera = camera

    def parse_light(self) -> None:
        self.advance()
        self.expect_symbol("{")
        location = self.parse_vec3()
        light = Light(location=location)
        self.consume_commas()
        while not self.at_end() and not self.match_symbol("}"):
            if self.match_ident("area_light"):
                self.parse_vec3()
                self.consume_commas()
                self.parse_vec3()
                self.consume_commas()
                for _ in range(2):
                    if self.reflection_number_starts_here():
                        self.parse_number(default=0.0)
                        self.consume_commas()
                continue
            elif self.match_ident("adaptive"):
                if self.reflection_number_starts_here():
                    self.parse_number(default=0.0)
            elif self.match_ident("fade_distance", "fade_power", "tightness"):
                if self.reflection_number_starts_here():
                    self.parse_number(default=0.0)
            elif self.match_ident("jitter", "circular", "orient", "shadowless", "media_interaction", "media_attenuation"):
                pass
            elif self.color_starts_here(allow_named=False):
                color, _ = self.parse_color_expression()
                light.color = color
            elif self.match_ident("parallel"):
                light.parallel = True
            elif self.match_ident("spotlight"):
                light.spotlight = True
            elif self.match_ident("point_at"):
                light.point_at = self.parse_vec3()
            elif self.match_ident("radius"):
                light.radius = math.radians(self.parse_number(default=40.0))
            elif self.match_ident("falloff"):
                light.falloff = math.radians(self.parse_number(default=60.0))
            else:
                self.skip_one_or_block()
            self.consume_commas()
        self.scene.lights.append(light)

    def parse_background(self) -> None:
        self.advance()
        self.expect_symbol("{")
        while not self.at_end() and not self.match_symbol("}"):
            if self.color_starts_here(allow_named=False):
                color, _ = self.parse_color_expression()
                self.scene.background = color
            else:
                self.skip_one_or_block()
            self.consume_commas()

    def parse_sky_sphere(self) -> None:
        self.advance()
        self.expect_symbol("{")
        sky: Optional[SkyBackground] = None
        while not self.at_end() and not self.match_symbol("}"):
            if self.peek().is_ident("pigment"):
                parsed = self.parse_sky_sphere_pigment()
                if parsed is not None:
                    sky = parsed
            else:
                self.skip_one_or_block()
            self.consume_commas()
        if sky is not None:
            self.scene.sky_background = sky

    def parse_sky_sphere_pigment(self) -> Optional[SkyBackground]:
        mat = self.parse_pigment()
        pigment = mat.procedural_pigment
        if pigment is None or pigment.pattern != "gradient":
            return None
        stops = sorted(pigment.color_map, key=lambda stop: stop.position)
        if len(stops) < 2:
            return None
        colors = [stop.color for stop in stops]
        angles = [clamp(stop.position, 0.0, 1.0) * math.pi for stop in stops[1:]]
        return SkyBackground(colors=colors, angles=angles)

    def parse_fog(self) -> None:
        self.advance()
        self.expect_symbol("{")
        fog = FogSettings()
        while not self.at_end() and not self.match_symbol("}"):
            if self.match_ident("distance"):
                fog.visibility_range = max(0.0, self.parse_number(default=fog.visibility_range))
            elif self.color_starts_here(allow_named=False):
                color, _ = self.parse_color_expression()
                fog.color = color
            elif self.match_ident("fog_type"):
                fog.fog_type = "EXPONENTIAL" if int(self.parse_number(default=2.0)) == 2 else "LINEAR"
            else:
                self.skip_one_or_block()
            self.consume_commas()
        self.scene.fog = fog

    def parse_modifiers_until_end(self, node: Node) -> None:
        while not self.at_end() and not self.match_symbol("}"):
            if self.parse_modifier(node):
                self.consume_commas()
                continue
            self.skip_one_or_block()

    def parse_modifier(self, node: Node) -> bool:
        token = self.peek()
        if token.kind != "IDENT":
            return False
        key = token.value.lower()
        if key == "material":
            mat = self.parse_material()
            if node.material is None:
                node.material = mat
            else:
                node.material.merge_from(mat)
            return True
        if key == "texture":
            mat = self.parse_texture()
            if node.material is None:
                node.material = mat
            else:
                node.material.merge_from(mat)
            return True
        if key == "pigment":
            mat = self.parse_pigment(node.material.copy() if node.material else Material())
            node.material = mat
            return True
        if key == "finish":
            mat = node.material.copy() if node.material else Material()
            self.parse_finish_into(mat)
            node.material = mat
            return True
        if key == "normal":
            mat = node.material.copy() if node.material else Material()
            self.parse_normal_into(mat)
            node.material = mat
            return True
        if key in {"color", "colour"}:
            color, transparency = self.parse_color_expression()
            mat = node.material.copy() if node.material else Material()
            mat.apply_color(color, transparency)
            node.material = mat
            return True
        if key == "translate":
            self.advance()
            node.ops.append(TransformOp.translate(self.parse_vec3()))
            return True
        if key == "scale":
            self.advance()
            if self.peek().kind == "SYMBOL" and self.peek().value == "<" or (
                self.peek().kind == "IDENT" and self.peek().value in self.vectors
            ):
                scale = self.parse_vec3(default=(1.0, 1.0, 1.0))
            else:
                scalar = self.parse_number(default=1.0)
                scale = (scalar, scalar, scalar)
            node.ops.append(TransformOp.scale(scale))
            return True
        if key == "rotate":
            self.advance()
            angles = self.parse_vec3(default=(0.0, 0.0, 0.0))
            node.ops.extend(euler_rotate_ops(angles))
            return True
        if key == "transform":
            node.ops.extend(self.parse_transform_block())
            return True
        if key == "open":
            self.advance()
            node.params["open"] = True
            return True
        if key == "matrix":
            self.advance()
            self.warn("ignored matrix transform; use translate/rotate/scale for best conversion", token)
            self.skip_vector_or_values(12)
            return True
        if key in {"interior", "photons", "bounded_by", "clipped_by"}:
            self.advance()
            self.skip_possible_block()
            return True
        if key == "no_shadow":
            self.advance()
            node.no_shadow = True
            return True
        return False

    def parse_transform_block(self) -> list[TransformOp]:
        self.advance()
        ops: list[TransformOp] = []
        if self.peek().kind == "IDENT" and self.peek().value in self.transforms:
            ops.extend(copy.deepcopy(self.transforms[self.advance().value]))
            return ops
        if not self.expect_symbol("{"):
            return ops
        while not self.at_end() and not self.match_symbol("}"):
            if self.peek().kind == "IDENT" and self.peek().value in self.transforms:
                ops.extend(copy.deepcopy(self.transforms[self.advance().value]))
            elif self.match_ident("translate"):
                ops.append(TransformOp.translate(self.parse_vec3()))
            elif self.match_ident("scale"):
                if self.peek().kind == "SYMBOL" and self.peek().value == "<" or (
                    self.peek().kind == "IDENT" and self.peek().value in self.vectors
                ):
                    scale = self.parse_vec3(default=(1.0, 1.0, 1.0))
                else:
                    scalar = self.parse_number(default=1.0)
                    scale = (scalar, scalar, scalar)
                ops.append(TransformOp.scale(scale))
            elif self.match_ident("rotate"):
                ops.extend(euler_rotate_ops(self.parse_vec3(default=(0.0, 0.0, 0.0))))
            elif self.match_ident("matrix"):
                self.skip_vector_or_values(12)
            else:
                self.skip_one_or_block()
            self.consume_commas()
        return ops

    def parse_material(self) -> Material:
        self.advance()
        mat = Material()
        if self.peek().kind == "IDENT" and self.peek().value in self.materials:
            mat.merge_from(self.materials[self.advance().value])
            return mat
        self.expect_symbol("{")
        while not self.at_end() and not self.match_symbol("}"):
            if self.peek().kind == "IDENT" and self.peek().value in self.materials:
                mat.merge_from(self.materials[self.advance().value])
            elif self.peek().is_ident("texture"):
                mat.merge_from(self.parse_texture())
            elif self.peek().is_ident("pigment"):
                mat.merge_from(self.parse_pigment(mat.copy()))
            elif self.peek().is_ident("finish"):
                self.parse_finish_into(mat)
            elif self.peek().is_ident("normal"):
                self.parse_normal_into(mat)
            else:
                self.skip_one_or_block()
            self.consume_commas()
        return mat

    def parse_texture(self) -> Material:
        self.advance()
        mat = Material()
        if self.peek().kind == "IDENT" and self.peek().value in self.materials:
            mat.merge_from(self.materials[self.advance().value])
            return mat
        self.expect_symbol("{")
        while not self.at_end() and not self.match_symbol("}"):
            if self.peek().kind == "IDENT" and self.peek().value in self.materials:
                mat.merge_from(self.materials[self.advance().value])
            elif self.peek().is_ident("pigment"):
                mat.merge_from(self.parse_pigment(mat.copy()))
            elif self.peek().is_ident("finish"):
                self.parse_finish_into(mat)
            elif self.peek().is_ident("normal"):
                self.parse_normal_into(mat)
            elif self.color_starts_here(allow_named=True):
                color, transparency = self.parse_color_expression()
                mat.apply_color(color, transparency)
            elif self.peek().is_ident("texture_map", "pigment_map", "normal_map"):
                self.parse_material_map_into(mat, self.peek().value.lower())
            elif self.parse_texture_modifier(mat):
                pass
            else:
                self.skip_one_or_block()
            self.consume_commas()
        return mat

    def parse_texture_modifier(self, mat: Material) -> bool:
        if self.match_ident("uv_mapping"):
            return True
        if self.match_ident("scale"):
            self.apply_texture_transform(mat, "scale", self.parse_vec3(default=(1.0, 1.0, 1.0)))
            return True
        if self.match_ident("rotate"):
            self.apply_texture_transform(mat, "rotate", self.parse_vec3(default=(0.0, 0.0, 0.0)))
            return True
        if self.match_ident("translate"):
            self.apply_texture_transform(mat, "translate", self.parse_vec3(default=(0.0, 0.0, 0.0)))
            return True
        if self.match_ident("matrix"):
            self.skip_vector_or_values(12)
            return True
        if self.match_ident("warp"):
            self.skip_possible_block()
            return True
        return False

    def apply_texture_transform(self, mat: Material, kind: str, value: Vec3) -> None:
        targets: list[TextureTransform] = []
        if mat.procedural_pigment is not None:
            targets.append(mat.procedural_pigment.transform)
        if mat.normal_pattern is not None:
            targets.append(mat.normal_pattern.transform)
        for transform in targets:
            if kind == "scale":
                transform.scale = tuple(transform.scale[idx] * value[idx] for idx in range(3))  # type: ignore[assignment]
            elif kind == "rotate":
                transform.rotate = tuple(transform.rotate[idx] + value[idx] for idx in range(3))  # type: ignore[assignment]
            elif kind == "translate":
                transform.translate = tuple(transform.translate[idx] + value[idx] for idx in range(3))  # type: ignore[assignment]

    def parse_pigment(self, mat: Optional[Material] = None) -> Material:
        self.advance()
        mat = mat or Material()
        if self.peek().kind == "IDENT" and self.peek().value in self.materials:
            mat.merge_from(self.materials[self.advance().value])
            return mat
        self.expect_symbol("{")
        pigment: Optional[ProceduralPigment] = None
        average_pending = False
        while not self.at_end() and not self.match_symbol("}"):
            if self.match_ident("average"):
                average_pending = True
            elif self.peek().kind == "IDENT" and self.peek().value in self.materials:
                mat.merge_from(self.materials[self.advance().value])
                pigment = copy.deepcopy(mat.procedural_pigment)
                average_pending = False
            elif self.peek().kind == "IDENT" and self.peek().value.lower() in PROCEDURAL_PIGMENT_PATTERNS:
                pigment = self.parse_procedural_pigment_start()
                mat.apply_procedural_pigment(pigment)
                average_pending = False
            elif self.peek().is_ident("image_map"):
                image_texture = self.parse_image_map()
                if image_texture is not None:
                    mat.apply_image_texture(image_texture)
                average_pending = False
            elif self.peek().is_ident("color_map"):
                color_map = self.parse_color_map()
                if pigment is None:
                    pigment = ProceduralPigment("bozo")
                pigment.color_map = color_map
                mat.apply_procedural_pigment(pigment)
                average_pending = False
            elif pigment is not None and self.parse_pigment_modifier(pigment):
                mat.apply_procedural_pigment(pigment)
            elif self.peek().kind == "IDENT" and (named := named_color(self.colors, self.peek().value)) is not None:
                self.advance()
                color, transparency = named
                mat.apply_color(color, transparency)
                average_pending = False
            elif self.color_starts_here(allow_named=True):
                color, transparency = self.parse_color_expression()
                mat.apply_color(color, transparency)
                average_pending = False
            elif self.peek().is_ident("pigment_map", "texture_map", "warp"):
                if self.peek().is_ident("warp"):
                    self.advance()
                    self.skip_possible_block()
                elif average_pending and self.peek().is_ident("pigment_map"):
                    average_pigment = self.parse_average_pigment_map()
                    if average_pigment is not None:
                        pigment = average_pigment
                        mat.apply_procedural_pigment(pigment)
                else:
                    self.parse_material_map_into(mat, self.peek().value.lower())
                average_pending = False
            else:
                self.skip_one_or_block()
                average_pending = False
            self.consume_commas()
        return mat

    def parse_procedural_pigment_start(self) -> ProceduralPigment:
        pattern = self.advance().value.lower()
        pigment = ProceduralPigment(pattern, default_color_map_for_pattern(pattern))
        if pattern == "mandel" and (
            self.peek().kind == "NUMBER"
            or (self.peek().kind == "IDENT" and self.number_value(self.peek().value) is not None)
        ):
            pigment.mandel_iterations = max(1, int(self.parse_number(default=float(pigment.mandel_iterations))))
        elif pattern == "julia":
            if self.peek().kind == "SYMBOL" and self.peek().value == "<":
                values = self.parse_vector_any(default=(*pigment.julia_constant, 0.0))
                if len(values) >= 2:
                    pigment.julia_constant = (float(values[0]), float(values[1]))
            self.consume_commas()
            if self.reflection_number_starts_here():
                pigment.mandel_iterations = max(1, int(self.parse_number(default=float(pigment.mandel_iterations))))
        elif pattern == "gradient":
            if self.peek().kind == "IDENT" and self.peek().value.lower() in VECTOR_NAMES:
                pigment.gradient_axis = VECTOR_NAMES[self.advance().value.lower()]
            elif self.peek().kind == "SYMBOL" and self.peek().value == "<":
                pigment.gradient_axis = v_norm(self.parse_vec3(default=(1.0, 0.0, 0.0)), (1.0, 0.0, 0.0))
        elif pattern == "checker":
            colors: list[ColorStop] = []
            if self.color_starts_here(allow_named=True):
                color, transparency = self.parse_color_expression()
                colors.append(ColorStop(0.0, color, transparency or 0.0))
                self.consume_commas()
                if self.color_starts_here(allow_named=True):
                    color, transparency = self.parse_color_expression()
                    colors.append(ColorStop(1.0, color, transparency or 0.0))
            if len(colors) == 2:
                pigment.color_map = colors
        elif pattern == "brick":
            self.parse_brick_pigment_start(pigment)
        return pigment

    def parse_brick_pigment_start(self, pigment: ProceduralPigment) -> None:
        colors: list[ColorStop] = []
        while len(colors) < 2:
            self.consume_commas()
            if self.peek().kind == "SYMBOL" and self.peek().value in {"}", "]"}:
                break
            if self.peek().kind == "IDENT" and self.peek().value.lower() in BRICK_PATTERN_MODIFIER_KEYWORDS:
                break
            parsed = self.parse_brick_color_list_item()
            if parsed is None:
                break
            colors.append(parsed)
        if colors:
            defaults = default_color_map_for_pattern("brick")
            merged = [
                ColorStop(0.0, colors[0].color, colors[0].transparency),
                defaults[1],
            ]
            if len(colors) >= 2:
                merged[1] = ColorStop(1.0, colors[1].color, colors[1].transparency)
            pigment.color_map = merged

    def parse_brick_color_list_item(self) -> Optional[ColorStop]:
        if self.peek().is_ident("pigment"):
            pigment_material = self.parse_pigment()
            return ColorStop(0.0, pigment_material.pigment_color, pigment_material.pigment_transparency)
        if (
            self.peek().is_ident("color", "colour")
            and self.peek(1).kind == "IDENT"
            and self.peek(1).value.lower() in BRICK_PATTERN_MODIFIER_KEYWORDS
        ):
            return None
        if self.color_starts_here(allow_named=True) or (
            self.peek().kind == "SYMBOL" and self.peek().value in {"<", "("}
        ):
            color, transparency = self.parse_color_expression()
            return ColorStop(0.0, color, transparency or 0.0)
        if self.peek().kind == "IDENT" and self.peek().value.lower() not in BRICK_PATTERN_MODIFIER_KEYWORDS:
            mark = self.i
            try:
                values = value_as_vector(self.parse_value())
                if len(values) >= 3:
                    color = tuple(clamp(values[idx] if idx < len(values) else 0.0) for idx in range(3))
                    transparency = clamp(values[3]) if len(values) >= 4 else 0.0
                    return ColorStop(0.0, color, transparency)
            except Exception:
                pass
            self.i = mark
        return None

    def parse_pigment_modifier(self, pigment: ProceduralPigment) -> bool:
        if self.match_ident("brick_size"):
            pigment.brick_size = self.parse_vec3(default=pigment.brick_size)
            return True
        if self.match_ident("mortar"):
            pigment.mortar = max(0.0, self.parse_number(default=pigment.mortar))
            return True
        if self.match_ident("scale"):
            pigment.transform.scale = self.parse_vec3(default=(1.0, 1.0, 1.0))
            return True
        if self.match_ident("rotate"):
            pigment.transform.rotate = self.parse_vec3(default=(0.0, 0.0, 0.0))
            return True
        if self.match_ident("translate"):
            pigment.transform.translate = self.parse_vec3(default=(0.0, 0.0, 0.0))
            return True
        if self.match_ident("turbulence"):
            pigment.turbulence = max(0.0, self.parse_number(default=0.0))
            return True
        if self.match_ident("omega"):
            pigment.omega = max(0.0, self.parse_number(default=0.5))
            return True
        if self.match_ident("lambda"):
            pigment.lambda_value = max(1e-6, self.parse_number(default=2.0))
            return True
        if self.match_ident("octaves"):
            pigment.octaves = max(1, int(self.parse_number(default=4.0)))
            return True
        if self.match_ident("max_iteration", "max_iterations", "iterations"):
            pigment.mandel_iterations = max(1, int(self.parse_number(default=float(pigment.mandel_iterations))))
            return True
        return False

    def parse_color_map(self) -> list[ColorStop]:
        self.advance()
        self.expect_symbol("{")
        stops: list[ColorStop] = []
        while not self.at_end() and not self.match_symbol("}"):
            if self.match_symbol("["):
                position = clamp(self.parse_number(default=0.0))
                self.consume_commas()
                if self.color_starts_here(allow_named=True):
                    color, transparency = self.parse_color_expression()
                    stops.append(ColorStop(position, color, transparency or 0.0))
                else:
                    self.skip_one_or_block()
                while not self.at_end() and not self.match_symbol("]"):
                    self.skip_one_or_block()
                self.consume_commas()
                continue
            self.skip_one_or_block()
        return sorted(stops, key=lambda stop: stop.position) or uncertain_color_map()

    def parse_material_map_into(self, mat: Material, map_name: str) -> None:
        self.advance()
        if not self.expect_symbol("{"):
            return
        selected = False
        while not self.at_end() and not self.match_symbol("}"):
            if self.match_symbol("["):
                if self.reflection_number_starts_here():
                    self.parse_number(default=0.0)
                self.consume_commas()
                entry = mat.copy()
                matched = self.parse_material_map_entry_into(entry, map_name)
                if matched and not selected:
                    mat.merge_from(entry)
                    selected = True
                while not self.at_end() and not self.match_symbol("]"):
                    self.skip_one_or_block()
                self.consume_commas()
                continue
            if self.match_ident("average"):
                self.consume_commas()
                continue
            if self.match_ident("warp"):
                self.skip_possible_block()
                self.consume_commas()
                continue
            self.skip_one_or_block()

    def parse_average_pigment_map(self) -> Optional[ProceduralPigment]:
        self.advance()
        if not self.expect_symbol("{"):
            return None
        layers: list[tuple[float, ProceduralPigment]] = []
        while not self.at_end() and not self.match_symbol("}"):
            if self.match_symbol("["):
                weight = 1.0
                if self.reflection_number_starts_here():
                    weight = max(0.0, self.parse_number(default=1.0))
                self.consume_commas()
                pigment = self.parse_pigment_map_layer()
                if pigment is not None and weight > 0.0:
                    layers.append((weight, pigment))
                while not self.at_end() and not self.match_symbol("]"):
                    self.skip_one_or_block()
                self.consume_commas()
                continue
            self.skip_one_or_block()
        if not layers:
            return None
        return make_average_pigment(layers)

    def parse_pigment_map_layer(self) -> Optional[ProceduralPigment]:
        if self.peek().kind == "IDENT" and self.peek().value in self.materials:
            mat = Material()
            mat.merge_from(self.materials[self.advance().value])
            return material_to_pigment(mat)
        if self.peek().is_ident("texture"):
            return material_to_pigment(self.parse_texture())
        if self.peek().is_ident("pigment"):
            return material_to_pigment(self.parse_pigment())
        if self.peek().is_ident("color", "colour") or self.color_starts_here(allow_named=True):
            color, transparency = self.parse_color_expression()
            return constant_pigment(color, transparency or 0.0)
        if self.peek().kind == "IDENT" and self.peek().value.lower() in PROCEDURAL_PIGMENT_PATTERNS:
            pigment = self.parse_procedural_pigment_start()
            while not self.at_end() and not (self.peek().kind == "SYMBOL" and self.peek().value in {"]", "}"}):
                if self.peek().is_ident("color_map"):
                    pigment.color_map = self.parse_color_map()
                elif self.peek().is_ident("warp"):
                    self.advance()
                    self.skip_possible_block()
                elif self.parse_pigment_modifier(pigment):
                    pass
                else:
                    self.skip_one_or_block()
                self.consume_commas()
            return pigment
        return None

    def parse_material_map_entry_into(self, mat: Material, map_name: str) -> bool:
        if self.peek().kind == "IDENT" and self.peek().value in self.materials:
            mat.merge_from(self.materials[self.advance().value])
            return True
        if self.peek().is_ident("texture"):
            mat.merge_from(self.parse_texture())
            return True
        if self.peek().is_ident("pigment"):
            mat.merge_from(self.parse_pigment(mat.copy()))
            return True
        if self.peek().is_ident("normal"):
            self.parse_normal_into(mat)
            return True
        if self.color_starts_here(allow_named=True):
            color, transparency = self.parse_color_expression()
            mat.apply_color(color, transparency)
            return True
        if map_name == "pigment_map":
            pigment = self.parse_pigment_map_layer()
            if pigment is not None:
                mat.apply_procedural_pigment(pigment)
                return True
        if map_name == "normal_map":
            return self.parse_bare_normal_map_entry(mat)
        return False

    def parse_bare_normal_map_entry(self, mat: Material) -> bool:
        if self.peek().kind == "IDENT" and self.peek().value in self.normals:
            mat.normal_pattern = copy.deepcopy(self.normals[self.advance().value])
            return True
        if self.peek().kind != "IDENT" or self.peek().value.lower() not in NORMAL_PATTERNS:
            return False
        normal = NormalPattern(self.normal_pattern_alias(self.advance().value.lower()))
        if self.reflection_number_starts_here():
            normal.strength = max(0.0, self.parse_number(default=normal.strength))
        while not self.at_end() and not (self.peek().kind == "SYMBOL" and self.peek().value == "]"):
            if self.match_ident("scale"):
                normal.transform.scale = self.parse_vec3(default=(1.0, 1.0, 1.0))
            elif self.match_ident("rotate"):
                normal.transform.rotate = self.parse_vec3(default=(0.0, 0.0, 0.0))
            elif self.match_ident("translate"):
                normal.transform.translate = self.parse_vec3(default=(0.0, 0.0, 0.0))
            elif self.match_ident("turbulence"):
                normal.turbulence = max(0.0, self.parse_number(default=0.0))
            elif self.peek().kind == "SYMBOL" and self.peek().value == ",":
                self.advance()
            else:
                break
        mat.normal_pattern = normal
        return True

    def parse_image_map(self) -> Optional[ImageTextureRef]:
        self.advance()
        if not self.expect_symbol("{"):
            return None
        url: Optional[str] = None
        while not self.at_end() and not self.match_symbol("}"):
            if self.peek().kind == "STRING":
                url = self.advance().value
            else:
                self.skip_one_or_block()
            self.consume_commas()
        return ImageTextureRef(url) if url else None

    def parse_normal_into(self, mat: Material) -> None:
        self.advance()
        if not self.expect_symbol("{"):
            return
        normal = NormalPattern("bumps")
        found_pattern = False
        while not self.at_end() and not self.match_symbol("}"):
            if self.peek().kind == "IDENT" and self.peek().value in self.normals:
                normal = copy.deepcopy(self.normals[self.advance().value])
                found_pattern = True
            elif self.peek().kind == "IDENT" and self.peek().value.lower() in NORMAL_PATTERNS:
                normal.pattern = self.normal_pattern_alias(self.advance().value.lower())
                found_pattern = True
                if not self.at_end() and not (self.peek().kind == "SYMBOL" and self.peek().value in {"}", ","}):
                    normal.strength = max(0.0, self.parse_number(default=normal.strength))
            elif self.match_ident("average"):
                found_pattern = True
            elif self.peek().is_ident("normal_map"):
                mapped = self.parse_normal_map()
                if mapped is not None:
                    normal = mapped
                    found_pattern = True
            elif self.match_ident("scale"):
                normal.transform.scale = self.parse_vec3(default=(1.0, 1.0, 1.0))
            elif self.match_ident("rotate"):
                normal.transform.rotate = self.parse_vec3(default=(0.0, 0.0, 0.0))
            elif self.match_ident("translate"):
                normal.transform.translate = self.parse_vec3(default=(0.0, 0.0, 0.0))
            elif self.match_ident("turbulence"):
                normal.turbulence = max(0.0, self.parse_number(default=0.0))
            else:
                self.skip_one_or_block()
            self.consume_commas()
        if found_pattern:
            mat.normal_pattern = normal

    def normal_pattern_alias(self, pattern: str) -> str:
        if pattern == "waves":
            return "ripples"
        if pattern in {"dents", "granite", "agate", "marble", "bozo"}:
            return "bumps"
        return pattern

    def parse_normal_map(self) -> Optional[NormalPattern]:
        self.advance()
        if not self.expect_symbol("{"):
            return None
        first: Optional[NormalPattern] = None
        while not self.at_end() and not self.match_symbol("}"):
            if self.match_symbol("["):
                if self.peek().kind == "NUMBER":
                    self.advance()
                if self.peek().kind == "IDENT" and self.peek().value.lower() in NORMAL_PATTERNS:
                    normal = NormalPattern(self.normal_pattern_alias(self.advance().value.lower()))
                    if self.peek().kind == "NUMBER":
                        normal.strength = max(0.0, self.parse_number(default=normal.strength))
                    while not self.at_end() and not self.match_symbol("]"):
                        if self.match_ident("scale"):
                            normal.transform.scale = self.parse_vec3(default=(1.0, 1.0, 1.0))
                        elif self.match_ident("rotate"):
                            normal.transform.rotate = self.parse_vec3(default=(0.0, 0.0, 0.0))
                        elif self.match_ident("translate"):
                            normal.transform.translate = self.parse_vec3(default=(0.0, 0.0, 0.0))
                        elif self.match_ident("turbulence"):
                            normal.turbulence = max(0.0, self.parse_number(default=0.0))
                        else:
                            self.skip_one_or_block()
                    if first is None:
                        first = normal
                else:
                    while not self.at_end() and not self.match_symbol("]"):
                        self.skip_one_or_block()
                self.consume_commas()
                continue
            self.skip_one_or_block()
        return first

    def parse_interior(self) -> InteriorSettings:
        self.advance()
        interior = InteriorSettings()
        if not self.expect_symbol("{"):
            return interior
        while not self.at_end() and not self.match_symbol("}"):
            if self.peek().kind == "IDENT" and self.peek().value in self.interiors:
                interior = copy.deepcopy(self.interiors[self.advance().value])
            elif self.match_ident("ior"):
                interior.ior = self.parse_number(default=interior.ior or 1.0)
            elif self.match_ident("fade_distance"):
                interior.fade_distance = self.parse_number(default=0.0)
            elif self.match_ident("fade_power"):
                interior.fade_power = self.parse_number(default=0.0)
            elif self.match_ident("fade_color"):
                if self.color_starts_here(allow_named=True):
                    color, _ = self.parse_color_expression()
                else:
                    color = self.parse_vec3(default=(1.0, 1.0, 1.0))
                interior.fade_color = color
            else:
                self.skip_one_or_block()
            self.consume_commas()
        return interior

    def parse_finish_into(self, mat: Material) -> None:
        self.advance()
        self.expect_symbol("{")
        while not self.at_end() and not self.match_symbol("}"):
            if self.match_ident("ambient"):
                mat.has_explicit_ambient = True
                mat.ambient = clamp(self.parse_number(default=0.2))
            elif self.match_ident("diffuse"):
                value = clamp(self.parse_number(default=0.8))
                mat.diffuse_factor = clamp(mat.diffuse_factor * value)
                mat.sync_diffuse_from_pigment()
            elif self.match_ident("phong", "specular"):
                value = clamp(self.parse_number(default=0.5))
                mat.specular = (value, value, value)
            elif self.match_ident("roughness"):
                rough = max(self.parse_number(default=0.05), 0.001)
                mat.roughness_value = rough
                mat.shininess = clamp(1.0 - rough)
            elif self.match_ident("phong_size"):
                mat.phong_size = max(0.0, self.parse_number(default=40.0))
            elif self.match_ident("metallic"):
                mat.metallic = True
                mat.specular = mat.diffuse
            elif self.match_ident("emission"):
                mat.has_explicit_emission = True
                if self.color_starts_here(allow_named=False):
                    color, _ = self.parse_color_expression()
                    mat.scalar_emission = None
                    mat.emissive = color
                else:
                    scalar_emission = not (self.peek().kind == "SYMBOL" and self.peek().value == "<")
                    value = self.parse_vector_any(default=(0.0, 0.0, 0.0))
                    if scalar_emission:
                        emission = clamp(value[0] if value else 0.0)
                        mat.scalar_emission = emission
                        mat.emissive = (emission, emission, emission)
                    else:
                        mat.scalar_emission = None
                        mat.emissive = tuple(clamp(value[idx] if idx < len(value) else 0.0) for idx in range(3))  # type: ignore[assignment]
            elif self.match_ident("reflection"):
                self.parse_reflection_into(mat)
            else:
                self.skip_one_or_block()
            self.consume_commas()

    def parse_reflection_into(self, mat: Material) -> None:
        color: Optional[Vec3] = None
        scalar_values: list[float] = []
        reflection_min: Optional[float] = None
        reflection_max: Optional[float] = None
        explicit_reflection_max = False
        metallic = False
        falloff: Optional[float] = None
        legacy_scalar = False

        if self.match_symbol("{"):
            while not self.at_end() and not self.match_symbol("}"):
                if self.match_ident("min"):
                    reflection_min = clamp(self.parse_number(default=0.0))
                elif self.match_ident("max"):
                    reflection_max = clamp(self.parse_number(default=0.0))
                    explicit_reflection_max = True
                elif self.match_ident("metallic"):
                    metallic = True
                    if self.reflection_number_starts_here():
                        metallic = self.parse_number(default=1.0) > 0.0
                elif self.match_ident("falloff"):
                    falloff = max(0.0, self.parse_number(default=0.0))
                elif self.match_ident("fresnel"):
                    if self.reflection_number_starts_here():
                        self.parse_number(default=1.0)
                    elif self.peek().is_ident("on", "off", "true", "false"):
                        self.advance()
                elif self.reflection_color_starts_here():
                    parsed_color, _ = self.parse_color_expression()
                    color = parsed_color
                elif self.peek().kind == "SYMBOL" and self.peek().value == "<":
                    values = self.parse_vector_any(default=(0.0, 0.0, 0.0))
                    color = tuple(clamp(values[idx] if idx < len(values) else 0.0) for idx in range(3))  # type: ignore[assignment]
                elif self.reflection_number_starts_here():
                    scalar_values.append(clamp(self.parse_number(default=0.0)))
                else:
                    unsupported = self.advance()
                    self.warn(f"ignored unsupported reflection option '{unsupported.value}'", unsupported)
                    if not (self.peek().kind == "SYMBOL" and self.peek().value in {"}", ","}):
                        self.skip_one_or_block()
                self.consume_commas()
        elif self.reflection_color_starts_here():
            color, _ = self.parse_color_expression()
        elif self.peek().kind == "SYMBOL" and self.peek().value == "<":
            values = self.parse_vector_any(default=(0.0, 0.0, 0.0))
            color = tuple(clamp(values[idx] if idx < len(values) else 0.0) for idx in range(3))  # type: ignore[assignment]
        else:
            value = clamp(self.parse_number(default=0.0))
            scalar_values.append(value)
            legacy_scalar = True

        if reflection_min is None and len(scalar_values) >= 2:
            reflection_min = scalar_values[0]
        if reflection_max is None:
            if len(scalar_values) >= 2:
                reflection_max = scalar_values[1]
                explicit_reflection_max = True
            elif len(scalar_values) == 1:
                reflection_max = scalar_values[0]
                explicit_reflection_max = True
            elif color is not None:
                reflection_max = max(color)
            else:
                reflection_max = 0.0
        reflection_min = clamp(reflection_min if reflection_min is not None else 0.0)
        reflection_max = clamp(reflection_max)
        if color is None:
            reflection_color = (reflection_max, reflection_max, reflection_max)
        elif explicit_reflection_max:
            peak = max(color)
            if peak > 1e-9:
                reflection_color = tuple(clamp((component / peak) * reflection_max) for component in color)  # type: ignore[assignment]
            else:
                reflection_color = (0.0, 0.0, 0.0)
        else:
            reflection_color = tuple(clamp(component) for component in color)  # type: ignore[assignment]

        mat.reflection_color = reflection_color
        mat.reflection_min = reflection_min
        mat.reflection_max = reflection_max
        mat.reflection_metallic = metallic
        mat.reflection_falloff = falloff
        if legacy_scalar and reflection_max > 0.0:
            boost = max(mat.specular[0], mat.specular[1], mat.specular[2], reflection_max)
            mat.specular = (boost, boost, boost)

    def reflection_color_starts_here(self) -> bool:
        if self.color_starts_here(allow_named=False):
            return True
        return self.peek().kind == "IDENT" and named_color(self.colors, self.peek().value) is not None

    def reflection_number_starts_here(self) -> bool:
        if self.peek().kind == "NUMBER":
            return True
        return self.peek().kind == "IDENT" and self.number_value(self.peek().value) is not None

    def parse_color_expression(self) -> tuple[Vec3, Optional[float]]:
        self.match_ident("color", "colour")
        if self.peek().kind == "IDENT":
            key = self.peek().value.lower()
            named = named_color(self.colors, self.peek().value)
            if named is not None:
                self.advance()
                color, transparency = named
                return self.apply_color_expression_scale(color, transparency)
            if key in COLOR_VALUE_KEYWORDS:
                mode = self.advance().value.lower()
                if mode.startswith("s"):
                    mode = mode[1:]
                values = self.parse_color_value_components(mode)
                color = tuple(clamp(values[i] if i < len(values) else 0.0) for i in range(3))  # type: ignore[assignment]
                transparency = None
                if mode in {"rgbf", "rgbt"} and len(values) >= 4:
                    transparency = clamp(values[3])
                elif mode == "rgbft" and len(values) >= 5:
                    transparency = clamp(max(values[3], values[4]))
                return self.apply_color_expression_scale(color, transparency)
            component_color = self.parse_component_color()
            if component_color:
                return self.apply_color_expression_scale(component_color[0], component_color[1])
            mark = self.i
            try:
                values = value_as_vector(self.parse_value())
                if len(values) >= 3:
                    color = tuple(clamp(values[i] if i < len(values) else 0.0) for i in range(3))  # type: ignore[assignment]
                    transparency = clamp(values[3]) if len(values) >= 4 else None
                    return self.apply_color_expression_scale(color, transparency)
            except Exception:
                self.i = mark
        mark = self.i
        try:
            values = value_as_vector(self.parse_value())
            if len(values) >= 3:
                color = tuple(clamp(values[i] if i < len(values) else 0.0) for i in range(3))  # type: ignore[assignment]
                transparency = clamp(values[3]) if len(values) >= 4 else None
                return self.apply_color_expression_scale(color, transparency)
        except Exception:
            self.i = mark
        if self.peek().kind == "SYMBOL" and self.peek().value == "<":
            values = self.parse_vector_any()
            color = tuple(clamp(values[i] if i < len(values) else 0.0) for i in range(3))  # type: ignore[assignment]
            transparency = clamp(values[3]) if len(values) >= 4 else None
            return self.apply_color_expression_scale(color, transparency)
        self.warn("could not parse color expression")
        self.skip_one_or_block()
        return uncertain_color((0.8, 0.8, 0.8)), None

    def parse_color_value_components(self, mode: str) -> tuple[float, ...]:
        try:
            value = self.parse_value()
            if isinstance(value, tuple):
                return tuple(float(component) for component in value)
            if isinstance(value, str):
                raise ValueError(value)
            scalar = float(value)
            if mode in {"rgbf", "rgbt"}:
                return (scalar, scalar, scalar, scalar)
            if mode == "rgbft":
                return (scalar, scalar, scalar, scalar, scalar)
            return (scalar, scalar, scalar)
        except Exception as exc:
            self.warn(f"expected color value: {exc}")
            self.skip_one_or_block()
            return uncertain_color((0.0, 0.0, 0.0))

    def apply_color_expression_scale(self, color: Vec3, transparency: Optional[float]) -> tuple[Vec3, Optional[float]]:
        while self.peek().kind == "SYMBOL" and self.peek().value in {"*", "/"}:
            op = self.advance().value
            scalar = self.parse_number(default=1.0)
            if op == "/":
                scalar = 1.0 / scalar if abs(scalar) > 1e-12 else 1.0
            color = tuple(clamp(component * scalar) for component in color)  # type: ignore[assignment]
        return color, transparency

    def parse_component_color(self) -> Optional[tuple[Vec3, Optional[float]]]:
        values = {"red": 0.0, "green": 0.0, "blue": 0.0}
        transparency: Optional[float] = None
        consumed = False
        while self.peek().kind == "IDENT":
            key = self.peek().value.lower()
            if key not in {"red", "green", "blue", "filter", "transmit", "alpha"}:
                break
            self.advance()
            val = self.parse_number(default=0.0)
            consumed = True
            if key in values:
                values[key] = clamp(val)
            else:
                transparency = clamp(val)
            self.consume_commas()
        if not consumed:
            return None
        return (values["red"], values["green"], values["blue"]), transparency

    def parse_vec3(self, default: Vec3 = (0.0, 0.0, 0.0)) -> Vec3:
        values = self.parse_vector_any(default=default)
        padded = list(values[:3])
        while len(padded) < 3:
            padded.append(default[len(padded)])
        return (float(padded[0]), float(padded[1]), float(padded[2]))

    def parse_vector_any(self, default: Iterable[float] = (0.0, 0.0, 0.0)) -> tuple[float, ...]:
        try:
            value = self.parse_value()
            if isinstance(value, tuple):
                return tuple(float(v) for v in value)
            if isinstance(value, str):
                raise ValueError(value)
            scalar = float(value)
            return (scalar, scalar, scalar)
        except Exception as exc:
            self.warn(f"expected vector: {exc}")
            self.skip_one_or_block()
            return tuple(default)

    def parse_number(self, default: float = 0.0) -> float:
        try:
            value = self.parse_value()
            if isinstance(value, tuple):
                return float(value[0]) if value else default
            if isinstance(value, str):
                raise ValueError(value)
            return float(value)
        except Exception as exc:
            self.warn(f"expected number: {exc}")
            self.skip_one_or_block()
            return default

    def parse_value(self) -> PovValue:
        evaluator = ExpressionEvaluator(self.tokens, self.i, self.expression_values(), self.functions)
        value = evaluator.parse_expression()
        if evaluator.i == self.i:
            raise ValueError(f"expected expression, found '{self.peek().value or self.peek().kind}'")
        self.i = evaluator.i
        return value

    def expression_values(self) -> dict[str, PovValue]:
        values: dict[str, PovValue] = {}
        values.update({name: value for name, value in self.numbers.items()})
        values.update({name: value for name, value in self.vectors.items()})
        values.update({name: value for name, value in self.symbols.items()})
        values.update({name.lower(): value for name, value in self.symbols.items()})
        values.update({name: value for name, value in self.arrays.items()})
        values.update({name.lower(): value for name, value in self.arrays.items()})
        for name, (color, transparency) in self.colors.items():
            values[name] = (*color, transparency)
        return values

    def number_value(self, name: str) -> Optional[float]:
        if name in self.numbers:
            return self.numbers[name]
        return self.numbers.get(name.lower())

    def skip_vector_or_values(self, target: int) -> None:
        if self.peek().kind == "SYMBOL" and self.peek().value == "<":
            self.parse_vector_any()
            return
        for _ in range(target):
            if self.at_end() or self.peek().kind == "SYMBOL" and self.peek().value == "}":
                return
            if self.peek().kind == "NUMBER":
                self.advance()
                self.consume_commas()
            else:
                self.skip_one_or_block()

    def skip_possible_block(self) -> None:
        if self.peek().kind == "SYMBOL" and self.peek().value == "{":
            self.skip_balanced()

    def parse_array_initializer(self) -> PovArray:
        self.advance()
        if self.peek().kind == "SYMBOL" and self.peek().value == "[":
            self.skip_balanced_symbols("[", "]")
        values: list[Any] = []
        if self.peek().kind == "SYMBOL" and self.peek().value == "{":
            self.advance()
            while not self.at_end() and not self.match_symbol("}"):
                try:
                    if self.color_starts_here(allow_named=True):
                        color, transparency = self.parse_color_expression()
                        if transparency is None:
                            values.append(color)
                        else:
                            values.append((*color, transparency))
                    else:
                        values.append(self.parse_value())
                except Exception:
                    self.skip_one_or_block()
                self.consume_commas()
        return PovArray(values)

    def skip_balanced_symbols(self, open_symbol: str, close_symbol: str) -> None:
        if not self.match_symbol(open_symbol):
            return
        depth = 1
        while not self.at_end() and depth:
            token = self.advance()
            if token.kind == "SYMBOL" and token.value == open_symbol:
                depth += 1
            elif token.kind == "SYMBOL" and token.value == close_symbol:
                depth -= 1

    def skip_one_or_block(self) -> None:
        if self.peek().kind == "IDENT" and self.peek(1).kind == "SYMBOL" and self.peek(1).value == "{":
            self.advance()
            self.skip_balanced()
        elif self.peek().kind == "SYMBOL" and self.peek().value == "{":
            self.skip_balanced()
        elif not self.at_end():
            self.advance()

    def skip_balanced(self) -> None:
        if not self.match_symbol("{"):
            return
        depth = 1
        while not self.at_end() and depth:
            token = self.advance()
            if token.kind == "SYMBOL" and token.value == "{":
                depth += 1
            elif token.kind == "SYMBOL" and token.value == "}":
                depth -= 1

    def skip_to_statement_end(self) -> None:
        depth = 0
        while not self.at_end():
            token = self.peek()
            if depth == 0 and token.kind == "SYMBOL" and token.value in {";", "}"}:
                return
            token = self.advance()
            if token.kind == "SYMBOL" and token.value == "{":
                depth += 1
            elif token.kind == "SYMBOL" and token.value == "}":
                depth = max(0, depth - 1)


def euler_rotate_ops(angles_deg: Vec3) -> list[TransformOp]:
    ops: list[TransformOp] = []
    axes: tuple[Vec3, Vec3, Vec3] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    for angle_deg, axis in zip(angles_deg, axes):
        if abs(angle_deg) > 1e-10:
            ops.append(TransformOp.rotate(axis, math.radians(angle_deg)))
    return ops


@dataclass
class BakedTexture:
    width: int
    height: int
    components: int
    pixels: list[int]


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def smoothstep(value: float) -> float:
    return value * value * (3.0 - 2.0 * value)


def hash_unit(ix: int, iy: int, iz: int = 0, seed: int = 0) -> float:
    n = ix * 374761393 + iy * 668265263 + iz * 2246822519 + seed * 3266489917
    n = (n ^ (n >> 13)) * 1274126177
    n = n ^ (n >> 16)
    return (n & 0xFFFFFFFF) / 0xFFFFFFFF


def value_noise(point: Vec3, seed: int = 0) -> float:
    x, y, z = point
    ix = math.floor(x)
    iy = math.floor(y)
    iz = math.floor(z)
    fx = smoothstep(x - ix)
    fy = smoothstep(y - iy)
    fz = smoothstep(z - iz)
    n = ix * 374761393 + iy * 668265263 + iz * 2246822519 + seed * 3266489917
    n = (n ^ (n >> 13)) * 1274126177
    n = n ^ (n >> 16)
    h000 = (n & 0xFFFFFFFF) / 0xFFFFFFFF
    n = (ix + 1) * 374761393 + iy * 668265263 + iz * 2246822519 + seed * 3266489917
    n = (n ^ (n >> 13)) * 1274126177
    n = n ^ (n >> 16)
    h100 = (n & 0xFFFFFFFF) / 0xFFFFFFFF
    n = ix * 374761393 + (iy + 1) * 668265263 + iz * 2246822519 + seed * 3266489917
    n = (n ^ (n >> 13)) * 1274126177
    n = n ^ (n >> 16)
    h010 = (n & 0xFFFFFFFF) / 0xFFFFFFFF
    n = (ix + 1) * 374761393 + (iy + 1) * 668265263 + iz * 2246822519 + seed * 3266489917
    n = (n ^ (n >> 13)) * 1274126177
    n = n ^ (n >> 16)
    h110 = (n & 0xFFFFFFFF) / 0xFFFFFFFF
    n = ix * 374761393 + iy * 668265263 + (iz + 1) * 2246822519 + seed * 3266489917
    n = (n ^ (n >> 13)) * 1274126177
    n = n ^ (n >> 16)
    h001 = (n & 0xFFFFFFFF) / 0xFFFFFFFF
    n = (ix + 1) * 374761393 + iy * 668265263 + (iz + 1) * 2246822519 + seed * 3266489917
    n = (n ^ (n >> 13)) * 1274126177
    n = n ^ (n >> 16)
    h101 = (n & 0xFFFFFFFF) / 0xFFFFFFFF
    n = ix * 374761393 + (iy + 1) * 668265263 + (iz + 1) * 2246822519 + seed * 3266489917
    n = (n ^ (n >> 13)) * 1274126177
    n = n ^ (n >> 16)
    h011 = (n & 0xFFFFFFFF) / 0xFFFFFFFF
    n = (ix + 1) * 374761393 + (iy + 1) * 668265263 + (iz + 1) * 2246822519 + seed * 3266489917
    n = (n ^ (n >> 13)) * 1274126177
    n = n ^ (n >> 16)
    h111 = (n & 0xFFFFFFFF) / 0xFFFFFFFF
    x00 = lerp(h000, h100, fx)
    x10 = lerp(h010, h110, fx)
    x01 = lerp(h001, h101, fx)
    x11 = lerp(h011, h111, fx)
    y0 = lerp(x00, x10, fy)
    y1 = lerp(x01, x11, fy)
    return lerp(y0, y1, fz)


def fbm(point: Vec3, octaves: int = 4, omega: float = 0.5, lambda_value: float = 2.0, seed: int = 0) -> float:
    total = 0.0
    amplitude = 1.0
    amplitude_total = 0.0
    frequency = 1.0
    for octave in range(max(1, octaves)):
        total += amplitude * value_noise(
            (point[0] * frequency, point[1] * frequency, point[2] * frequency),
            seed + octave * 17,
        )
        amplitude_total += amplitude
        amplitude *= omega
        frequency *= lambda_value
    return clamp(total / amplitude_total if amplitude_total else 0.0)


def apply_texture_transform(
    u: float,
    v: float,
    transform: TextureTransform,
    centered: bool = False,
    sample_domain: Optional[Vec3] = None,
) -> Vec3:
    if centered:
        x, y, z = u * 2.0 - 1.0, v * 2.0 - 1.0, 0.37
    else:
        domain = sample_domain or (4.0, 4.0, 0.37)
        x, y, z = u * domain[0], v * domain[1], domain[2]
    point = (x - transform.translate[0], y - transform.translate[1], z - transform.translate[2])
    rotate_x, rotate_y, rotate_z = transform.rotate
    if abs(rotate_x) > 1e-10:
        point = rotate_point(point, (1.0, 0.0, 0.0), math.radians(rotate_x))
    if abs(rotate_y) > 1e-10:
        point = rotate_point(point, (0.0, 1.0, 0.0), math.radians(rotate_y))
    if abs(rotate_z) > 1e-10:
        point = rotate_point(point, (0.0, 0.0, 1.0), math.radians(rotate_z))
    return (
        point[0] / (transform.scale[0] if abs(transform.scale[0]) > 1e-9 else 1.0),
        point[1] / (transform.scale[1] if abs(transform.scale[1]) > 1e-9 else 1.0),
        point[2] / (transform.scale[2] if abs(transform.scale[2]) > 1e-9 else 1.0),
    )


def rotate_point(point: Vec3, axis: Vec3, angle: float) -> Vec3:
    axis = v_norm(axis)
    c = math.cos(angle)
    s = math.sin(angle)
    return v_add(v_add(v_mul(point, c), v_mul(v_cross(axis, point), s)), v_mul(axis, v_dot(axis, point) * (1.0 - c)))


def turbulent_point(point: Vec3, amount: float, octaves: int, omega: float, lambda_value: float) -> Vec3:
    if amount <= 0.0:
        return point
    return (
        point[0] + (fbm(point, octaves, omega, lambda_value, 101) - 0.5) * amount,
        point[1] + (fbm(point, octaves, omega, lambda_value, 211) - 0.5) * amount,
        point[2] + (fbm(point, octaves, omega, lambda_value, 307) - 0.5) * amount,
    )


def cellular_value(point: Vec3, seed: int = 0) -> float:
    px, py, pz = point
    ix = math.floor(px)
    iy = math.floor(py)
    iz = math.floor(pz)
    nearest = 10.0
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                hx = ix + dx
                hy = iy + dy
                hz = iz + dz
                n = hx * 374761393 + hy * 668265263 + hz * 2246822519 + seed * 3266489917
                n = (n ^ (n >> 13)) * 1274126177
                n = n ^ (n >> 16)
                cx = hx + (n & 0xFFFFFFFF) / 0xFFFFFFFF
                n = hx * 374761393 + hy * 668265263 + hz * 2246822519 + (seed + 23) * 3266489917
                n = (n ^ (n >> 13)) * 1274126177
                n = n ^ (n >> 16)
                cy = hy + (n & 0xFFFFFFFF) / 0xFFFFFFFF
                n = hx * 374761393 + hy * 668265263 + hz * 2246822519 + (seed + 47) * 3266489917
                n = (n ^ (n >> 13)) * 1274126177
                n = n ^ (n >> 16)
                cz = hz + (n & 0xFFFFFFFF) / 0xFFFFFFFF
                distance_x = px - cx
                distance_y = py - cy
                distance_z = pz - cz
                distance = math.sqrt(distance_x * distance_x + distance_y * distance_y + distance_z * distance_z)
                if distance < nearest:
                    nearest = distance
    return clamp(nearest)


def brick_pattern_value(point: Vec3, brick_size: Vec3, mortar: float) -> float:
    sx = abs(brick_size[0]) if abs(brick_size[0]) > 1e-9 else 8.0
    sy = abs(brick_size[1]) if abs(brick_size[1]) > 1e-9 else 3.0
    mortar_width = clamp(mortar, 0.0, min(sx, sy) * 0.45)
    if mortar_width <= 1e-9:
        return 1.0
    row = math.floor(point[1] / sy)
    offset_x = sx * 0.5 if int(row) % 2 else 0.0
    local_x = (point[0] + offset_x) % sx
    local_y = point[1] % sy
    if (
        local_x < mortar_width
        or local_x > sx - mortar_width
        or local_y < mortar_width
        or local_y > sy - mortar_width
    ):
        return 0.0
    return 1.0


def brick_texture_domain(pigment: ProceduralPigment) -> Vec3:
    sx = abs(pigment.brick_size[0]) if abs(pigment.brick_size[0]) > 1e-9 else 8.0
    sy = abs(pigment.brick_size[1]) if abs(pigment.brick_size[1]) > 1e-9 else 3.0
    return sx, sy * 2.0, 0.37


def procedural_texture_sample_domain(pigment: ProceduralPigment) -> Optional[Vec3]:
    if pigment.pattern == "brick":
        return brick_texture_domain(pigment)
    return None


def procedural_value(
    pigment: ProceduralPigment,
    u: float,
    v: float,
    sample_domain: Optional[Vec3] = None,
) -> float:
    if pigment.pattern == "spherical":
        point = apply_texture_transform(u, v, pigment.transform, centered=True)
        point = turbulent_point(point, pigment.turbulence, pigment.octaves, pigment.omega, pigment.lambda_value)
        return clamp(v_len(point))
    if pigment.pattern == "radial":
        point = apply_texture_transform(u, v, pigment.transform, centered=True)
        point = turbulent_point(point, pigment.turbulence, pigment.octaves, pigment.omega, pigment.lambda_value)
        return (math.atan2(point[1], point[0]) / (2.0 * math.pi) + 1.0) % 1.0
    if pigment.pattern == "julia":
        point = apply_texture_transform(u, v, pigment.transform, centered=True)
        point = turbulent_point(point, pigment.turbulence, pigment.octaves, pigment.omega, pigment.lambda_value)
        x = point[0] * 1.5
        y = point[1] * 1.2
        cx, cy = pigment.julia_constant
        iterations = max(1, pigment.mandel_iterations)
        for idx in range(iterations):
            x, y = x * x - y * y + cx, 2.0 * x * y + cy
            if x * x + y * y > 4.0:
                return idx / iterations
        return 1.0
    point = apply_texture_transform(u, v, pigment.transform, sample_domain=sample_domain)
    point = turbulent_point(point, pigment.turbulence, pigment.octaves, pigment.omega, pigment.lambda_value)
    if pigment.pattern == "checker":
        return 1.0 if int(math.floor(point[0]) + math.floor(point[1]) + math.floor(point[2])) % 2 else 0.0
    if pigment.pattern == "brick":
        return brick_pattern_value(point, pigment.brick_size, pigment.mortar)
    if pigment.pattern == "gradient":
        coordinate = v_dot(point, pigment.gradient_axis)
        return coordinate - math.floor(coordinate)
    if pigment.pattern == "wood":
        radius = math.sqrt(point[0] * point[0] + point[2] * point[2])
        return radius * 4.0 - math.floor(radius * 4.0)
    if pigment.pattern == "marble":
        bands = point[0] + point[1] * 0.18 + fbm(point, pigment.octaves + 1, pigment.omega, pigment.lambda_value, 523) * 0.65
        return math.sin(bands * math.pi) * 0.5 + 0.5
    if pigment.pattern == "agate":
        radius = math.sqrt(point[0] * point[0] + point[1] * point[1])
        rings = radius * 5.5 + fbm(point, pigment.octaves + 1, pigment.omega, pigment.lambda_value, 587) * 0.8
        return math.sin(rings * math.pi) * 0.5 + 0.5
    if pigment.pattern == "wrinkles":
        value = fbm(point, pigment.octaves + 2, max(pigment.omega, 0.55), pigment.lambda_value, 643)
        return abs(value * 2.0 - 1.0)
    if pigment.pattern == "crackle":
        return clamp(cellular_value(point, 619) * 1.4)
    if pigment.pattern == "granite":
        grain = fbm(point, pigment.octaves + 1, pigment.omega, pigment.lambda_value, 431)
        flecks = abs(math.sin((point[0] * 2.1 + point[1] * 1.7 + point[2] * 1.3) * math.pi))
        return clamp(grain * 0.75 + flecks * 0.25)
    if pigment.pattern == "mandel":
        x0, y0 = mandel_complex_point(pigment, u, v)
        x = y = 0.0
        iterations = max(1, pigment.mandel_iterations)
        for idx in range(iterations):
            x, y = x * x - y * y + x0, 2.0 * x * y + y0
            if x * x + y * y > 4.0:
                return idx / iterations
        return 1.0
    return fbm(point, pigment.octaves, pigment.omega, pigment.lambda_value, 137)


def mandel_complex_point(pigment: ProceduralPigment, u: float, v: float) -> tuple[float, float]:
    x = (u - 0.5) * 3.0 - pigment.transform.translate[0]
    y = (v - 0.5) * 2.4 - pigment.transform.translate[1]
    rotate_z = math.radians(pigment.transform.rotate[2])
    if abs(rotate_z) > 1e-10:
        c = math.cos(rotate_z)
        s = math.sin(rotate_z)
        x, y = x * c - y * s, x * s + y * c
    scale_x = pigment.transform.scale[0] if abs(pigment.transform.scale[0]) > 1e-9 else 1.0
    scale_y = pigment.transform.scale[1] if abs(pigment.transform.scale[1]) > 1e-9 else 1.0
    point = (x / scale_x, y / scale_y, 0.0)
    if pigment.turbulence > 0.0:
        point = turbulent_point(point, pigment.turbulence, pigment.octaves, pigment.omega, pigment.lambda_value)
    return point[0], point[1]


def normal_pattern_value(normal: NormalPattern, u: float, v: float) -> float:
    point = apply_texture_transform(u, v, normal.transform)
    point = turbulent_point(point, normal.turbulence, 3, 0.5, 2.0)
    if normal.pattern == "wrinkles":
        value = fbm(point, 5, 0.55, 2.1, 877)
        return abs(value * 2.0 - 1.0)
    if normal.pattern == "crackle":
        return cellular_value(point, 971)
    if normal.pattern == "ripples":
        radius = math.sqrt(point[0] * point[0] + point[1] * point[1])
        return math.sin(radius * math.pi * 4.0) * 0.5 + 0.5
    return fbm(point, 4, 0.5, 2.0, 719)


def color_stop_at_sorted(stops: list[ColorStop], value: float) -> ColorStop:
    if not stops:
        return ColorStop(0.0, uncertain_color((0.8, 0.8, 0.8)), 0.0)
    if value <= stops[0].position:
        return stops[0]
    for left, right in zip(stops, stops[1:]):
        if value <= right.position:
            span = max(right.position - left.position, 1e-9)
            t = clamp((value - left.position) / span)
            color = (
                lerp(left.color[0], right.color[0], t),
                lerp(left.color[1], right.color[1], t),
                lerp(left.color[2], right.color[2], t),
            )
            return ColorStop(value, color, lerp(left.transparency, right.transparency, t))
    return stops[-1]


def color_stop_components_at_sorted(stops: list[ColorStop], value: float) -> tuple[float, float, float, float]:
    if not stops:
        color = uncertain_color((0.8, 0.8, 0.8))
        return color[0], color[1], color[2], 0.0
    if value <= stops[0].position:
        stop = stops[0]
        return stop.color[0], stop.color[1], stop.color[2], stop.transparency
    for left, right in zip(stops, stops[1:]):
        if value <= right.position:
            span = max(right.position - left.position, 1e-9)
            t = clamp((value - left.position) / span)
            return (
                lerp(left.color[0], right.color[0], t),
                lerp(left.color[1], right.color[1], t),
                lerp(left.color[2], right.color[2], t),
                lerp(left.transparency, right.transparency, t),
            )
    stop = stops[-1]
    return stop.color[0], stop.color[1], stop.color[2], stop.transparency


def pigment_has_alpha(pigment: ProceduralPigment) -> bool:
    if pigment.layers:
        return any(pigment_has_alpha(layer) for _, layer in pigment.layers)
    return any(stop.transparency > 1e-6 for stop in pigment.color_map)


def sample_procedural_pigment(
    pigment: ProceduralPigment,
    u: float,
    v: float,
    sample_domain: Optional[Vec3] = None,
) -> tuple[float, float, float, float]:
    if pigment.layers:
        total_weight = sum(max(0.0, weight) for weight, _ in pigment.layers)
        if total_weight <= 1e-9:
            color, transparency = fallback_color_for_pigment(pigment)
            return color[0], color[1], color[2], transparency
        red = green = blue = transparency = 0.0
        for weight, layer in pigment.layers:
            if weight <= 0.0:
                continue
            layer_domain = procedural_texture_sample_domain(layer)
            layer_red, layer_green, layer_blue, layer_transparency = sample_procedural_pigment(
                layer,
                u,
                v,
                layer_domain,
            )
            red += layer_red * weight
            green += layer_green * weight
            blue += layer_blue * weight
            transparency += layer_transparency * weight
        return (
            clamp(red / total_weight),
            clamp(green / total_weight),
            clamp(blue / total_weight),
            clamp(transparency / total_weight),
        )
    color_map = sorted(pigment.color_map, key=lambda stop: stop.position)
    value = procedural_value(pigment, u, v, sample_domain)
    return color_stop_components_at_sorted(color_map, value)


def color_stop_at(stops: list[ColorStop], value: float) -> ColorStop:
    return color_stop_at_sorted(sorted(stops, key=lambda stop: stop.position), value)


def apply_texture_display_lift(color: Vec3, lift_amount: float) -> Vec3:
    if lift_amount <= 0.0:
        return color
    lift = clamp(lift_amount, 0.0, 0.08)
    return tuple(clamp(component + (1.0 - component) * lift * 0.35) for component in color)  # type: ignore[return-value]


def apply_environment_display_lift(color: Vec3, lift_amount: float) -> Vec3:
    if lift_amount <= 0.0:
        return color
    lift_floor = clamp(lift_amount, 0.0, 0.24)
    peak = max(color)
    lifted = color
    if peak < lift_floor:
        if peak > 1e-9:
            lifted = tuple(max(component, (component / peak) * lift_floor) for component in color)  # type: ignore[assignment]
        else:
            lifted = (lift_floor, lift_floor, lift_floor)
    gamma = clamp(1.0 - lift_floor * 1.45, 0.74, 1.0)
    return tuple(clamp(component**gamma) for component in lifted)  # type: ignore[return-value]


def bake_procedural_texture(
    pigment: ProceduralPigment,
    normal: Optional[NormalPattern],
    size: int,
    texture_lift: float = 0.0,
    color_scale: float = 1.0,
    reflection_color: Vec3 = (0.0, 0.0, 0.0),
    include_alpha: bool = True,
    sample_domain: Optional[Vec3] = None,
) -> BakedTexture:
    size = max(2, min(512, int(size)))
    color_scale = clamp(color_scale)
    has_alpha = include_alpha and pigment_has_alpha(pigment)
    components = 4 if has_alpha else 3
    pixels: list[int] = []
    pixels_append = pixels.append
    normal_strength = clamp(normal.strength * 5.0, 0.0, 0.7) if normal is not None else 0.0
    for y in range(size):
        v = y / (size - 1)
        for x in range(size):
            u = x / (size - 1)
            red, green, blue, transparency = sample_procedural_pigment(pigment, u, v, sample_domain)
            brightness = 1.0
            if normal is not None:
                brightness += (normal_pattern_value(normal, u, v) - 0.5) * normal_strength
            color = (
                clamp(red * brightness * color_scale),
                clamp(green * brightness * color_scale),
                clamp(blue * brightness * color_scale),
            )
            color = reflection_blend_color(color, reflection_color)
            color = apply_texture_display_lift(color, texture_lift)
            r = int(round(color[0] * 255.0))
            g = int(round(color[1] * 255.0))
            b = int(round(color[2] * 255.0))
            if components == 4:
                a = int(round((1.0 - clamp(transparency)) * 255.0))
                pixels_append((r << 24) | (g << 16) | (b << 8) | a)
            else:
                pixels_append((r << 16) | (g << 8) | b)
    return BakedTexture(size, size, components, pixels)


def texture_signature(
    pigment: ProceduralPigment,
    normal: Optional[NormalPattern],
    size: int,
    texture_lift: float = 0.0,
    color_scale: float = 1.0,
    reflection_color: Vec3 = (0.0, 0.0, 0.0),
    include_alpha: bool = True,
    sample_domain: Optional[Vec3] = None,
) -> str:
    return repr(
        (
            pigment,
            normal,
            max(2, min(512, int(size))),
            round(clamp(texture_lift), 6),
            round(clamp(color_scale), 6),
            tuple(round(clamp(component), 6) for component in reflection_color),
            bool(include_alpha),
            None if sample_domain is None else tuple(round(float(component), 6) for component in sample_domain),
        )
    )


def scene_fill_amount(lighting: SceneLighting, options: ConvertOptions) -> float:
    if not options.auto_scene_lighting or not lighting.has_global_lighting():
        return 0.0
    amount = 0.0
    if lighting.ambient_light is not None:
        ambient_peak = max(lighting.ambient_light)
        amount = max(options.ambient_fill_floor, ambient_peak * 8.0)
    if lighting.radiosity_enabled:
        brightness = lighting.radiosity_brightness if lighting.radiosity_brightness is not None else 1.0
        amount = max(amount, options.ambient_fill_floor, brightness * options.radiosity_fill_strength)
    return clamp(amount, 0.0, 0.36)


def scene_texture_lift(fill_amount: float) -> float:
    if fill_amount <= 0.0:
        return 0.0
    return clamp(fill_amount * 0.10, 0.0, 0.04)


def scene_environment_lift(fill_amount: float) -> float:
    if fill_amount <= 0.0:
        return 0.0
    return clamp(fill_amount * 0.18, 0.02, 0.07)


def scene_display_color(color: Vec3, texture_lift: float) -> Vec3:
    return apply_environment_display_lift(color, texture_lift)


def scene_fill_color(lighting: SceneLighting) -> Vec3:
    if lighting.ambient_light is None:
        return (0.86, 0.9, 1.0)
    peak = max(lighting.ambient_light)
    if peak < 1e-9:
        return (0.86, 0.9, 1.0)
    return tuple(clamp(component / peak) for component in lighting.ambient_light)  # type: ignore[return-value]


def material_has_emitted_texture(material: Material, options: ConvertOptions) -> bool:
    return material.image_texture is not None or (
        material.procedural_pigment is not None and options.bake_procedural_textures
    )


def material_has_rgba_texture(material: Material, options: ConvertOptions) -> bool:
    return (
        material.procedural_pigment is not None
        and options.bake_procedural_textures
        and pigment_has_alpha(material.procedural_pigment)
    )


def material_has_baked_brick_texture(material: Material, options: ConvertOptions) -> bool:
    return (
        material.procedural_pigment is not None
        and material.procedural_pigment.pattern == "brick"
        and options.bake_procedural_textures
    )


def material_effective_transparency(material: Material) -> float:
    _, fallback_transparency = color_match_fallback_pigment(material)
    return clamp(max(material.transparency, material.pigment_transparency, fallback_transparency))


def material_tint(material: Material) -> Vec3:
    peak = max(material.pigment_color)
    if peak < 1e-9:
        return (1.0, 1.0, 1.0)
    return tuple(clamp(component / peak) for component in material.pigment_color)  # type: ignore[return-value]


def reflection_blend_color(color: Vec3, reflection_color: Vec3) -> Vec3:
    peak = max(reflection_color)
    if peak <= 1e-9:
        return color
    weight = clamp(peak * 0.35, 0.0, 0.35)
    tint = tuple(clamp(component / peak) for component in reflection_color)
    return tuple(clamp(color[idx] * (1.0 - weight) + tint[idx] * weight) for idx in range(3))  # type: ignore[return-value]


def color_match_fallback_pigment(material: Material) -> tuple[Vec3, float]:
    if material.procedural_pigment is None:
        return material.pigment_color, material.pigment_transparency
    return fallback_color_for_pigment(material.procedural_pigment)


def color_match_diffuse(material: Material, options: ConvertOptions) -> Vec3:
    pigment_color = material.pigment_color
    if material.procedural_pigment is not None and not options.bake_procedural_textures:
        pigment_color, _ = color_match_fallback_pigment(material)
    return tuple(clamp(component) for component in pigment_color)  # type: ignore[return-value]


def material_is_dark_detail(material: Material) -> bool:
    return (
        not material.has_explicit_emission
        and material.transparency <= 0.15
        and material.diffuse_factor <= 0.25
        and material.ambient <= 0.002
        and max(material.specular) <= 0.01
        and max(material.pigment_color) <= 0.025
    )


def material_is_transparent_volume(material: Material) -> bool:
    return material.transparency >= 0.5 and not material.has_explicit_emission and not (
        material.has_explicit_ambient and material.ambient >= 0.05
    )


def material_is_light_beam_volume(material: Material) -> bool:
    if material_effective_transparency(material) < 0.65:
        return False
    if material.diffuse_factor > 0.08:
        return False
    return material.has_explicit_emission or material.scalar_emission is not None or (
        material.has_explicit_ambient and material.ambient >= 0.05
    )


def material_light_beam_transparency(material: Material) -> float:
    return clamp(material_effective_transparency(material), 0.72, 0.985)


def node_is_light_beam_cone(node: Node, material: Material) -> bool:
    if node.kind != "cone" or not bool(node.params.get("open")) or not node.no_shadow:
        return False
    height = float(node.params.get("height", 0.0))
    r1 = float(node.params.get("r1", 0.0))
    r2 = float(node.params.get("r2", 0.0))
    larger_radius = max(r1, r2)
    if height < 1.0 or larger_radius < 0.12:
        return False
    if abs(r1 - r2) < max(0.03, larger_radius * 0.12):
        return False
    return material_is_light_beam_volume(material)


def material_has_intentional_glow(material: Material) -> bool:
    return material.has_explicit_emission or (material.has_explicit_ambient and material.ambient >= 0.05)


def node_tree_has_intentional_glow(node: Node, inherited_material: Material) -> bool:
    material = node.material or inherited_material
    if material_has_intentional_glow(material):
        return True
    return any(node_tree_has_intentional_glow(child, material) for child in node.children)


def scene_has_intentional_glow(scene: Scene) -> bool:
    inherited_material = Material()
    return any(node_tree_has_intentional_glow(node, inherited_material) for node in scene.nodes)


def material_output_diffuse(material: Material, options: ConvertOptions) -> Vec3:
    if color_match_mode(options):
        if material_has_emitted_texture(material, options):
            return (1.0, 1.0, 1.0)
        return color_match_diffuse(material, options)
    if material_has_emitted_texture(material, options):
        return (1.0, 1.0, 1.0)
    return material.diffuse


def material_output_transparency(
    material: Material,
    options: ConvertOptions,
    force_material_transparency: bool = False,
) -> float:
    if force_material_transparency:
        return material_light_beam_transparency(material)
    if material_has_rgba_texture(material, options):
        return 0.0
    return material.transparency


def material_output_specular(material: Material, options: ConvertOptions) -> Vec3:
    if not color_match_mode(options):
        return material.specular
    reflection_specular = material.reflection_color
    if material.reflection_metallic or material.metallic:
        tint = material_tint(material)
        reflection_specular = tuple(clamp(reflection_specular[idx] * tint[idx]) for idx in range(3))  # type: ignore[assignment]
    return tuple(max(material.specular[idx], reflection_specular[idx]) for idx in range(3))  # type: ignore[return-value]


def material_output_shininess(material: Material, options: ConvertOptions) -> float:
    if not color_match_mode(options):
        return material.shininess
    if material.phong_size is not None:
        return clamp(material.phong_size / 128.0)
    if material.roughness_value is not None:
        return clamp(1.0 / max(material.roughness_value * 128.0, 1e-9))
    return material.shininess


def material_base_emissive(material: Material, options: ConvertOptions) -> Vec3:
    emissive = material.emissive
    if material.scalar_emission is not None:
        tint = material_tint(material)
        emissive = tuple(clamp(component * material.scalar_emission) for component in tint)  # type: ignore[assignment]
    if color_match_mode(options):
        return emissive
    if material.has_explicit_ambient and material.ambient >= 0.05:
        tint = material_tint(material)
        ambient_strength = clamp(material.ambient * 0.35, 0.015, 0.12)
        ambient_emissive = tuple(clamp(component * ambient_strength) for component in tint)
        emissive = tuple(max(emissive[idx], ambient_emissive[idx]) for idx in range(3))  # type: ignore[assignment]
    return emissive


def material_texture_lift(material: Material, fill_amount: float) -> float:
    base_lift = scene_texture_lift(fill_amount)
    if base_lift <= 0.0:
        return 0.0
    pattern = material.procedural_pigment.pattern if material.procedural_pigment is not None else ""
    if pattern in {"checker", "brick", "wood"}:
        return 0.0
    if material_is_dark_detail(material) or material_is_transparent_volume(material):
        return 0.0
    if material_has_intentional_glow(material):
        return 0.0
    if max(material.specular) >= 0.30 and material.ambient <= 0.003:
        return 0.0
    if material.transparency >= 0.15:
        return 0.0
    if max(material.pigment_color) <= 0.08:
        return clamp(base_lift, 0.0, 0.035)
    return 0.0


def material_texture_color_scale(material: Material, options: Optional[ConvertOptions] = None) -> float:
    if (
        options is not None
        and color_match_mode(options)
        and material.procedural_pigment is not None
    ):
        return 1.0
    if material.procedural_pigment is not None and (
        pigment_has_alpha(material.procedural_pigment) or material_effective_transparency(material) >= 0.5
    ):
        return 1.0
    if (
        material.transparency >= 0.5
        and material.diffuse_factor < 0.01
        and material.has_explicit_ambient
        and material.ambient > 0.0
    ):
        return clamp(material.ambient, 0.0, 0.08)
    return material.diffuse_factor


def material_emissive_with_fill(material: Material, fill_amount: float, options: ConvertOptions) -> Vec3:
    emissive = material_base_emissive(material, options)
    if color_match_mode(options):
        return emissive
    if fill_amount <= 0.0:
        return emissive
    if material_has_emitted_texture(material, options):
        return emissive
    if material_is_dark_detail(material) or material_is_transparent_volume(material) or material_has_intentional_glow(material):
        return emissive
    diffuse_peak = max(material.diffuse)
    floor = clamp(fill_amount * 0.16, 0.025, 0.06)
    tint = material_tint(material)
    hue_floor = tuple(component * floor for component in tint)
    fill = tuple(
        clamp(max(material.diffuse[idx] * fill_amount, hue_floor[idx]))
        for idx in range(3)
    )
    if diffuse_peak < 1e-9:
        fill = hue_floor
    return tuple(max(emissive[idx], fill[idx]) for idx in range(3))  # type: ignore[return-value]


class VrmlWriter:
    def __init__(self, scene: Scene, warnings: list[str], options: Optional[ConvertOptions] = None) -> None:
        self.scene = scene
        self.warnings = warnings
        self.options = options or ConvertOptions()
        self.lines: list[str] = []
        self.texture_defs: dict[str, str] = {}
        self.writer_warning_keys: set[str] = set()
        self.next_texture_id = 1
        self.next_no_shadow_id = 1
        self.has_intentional_glow = scene_has_intentional_glow(scene)
        self.fill_amount = 0.0 if color_match_mode(self.options) else scene_fill_amount(scene.lighting, self.options)
        self.environment_lift = scene_environment_lift(self.fill_amount)

    def write(self, title: str = "Converted POV-Ray scene") -> str:
        glow_info = POV_INTENTIONAL_GLOW_INFO_TRUE if self.has_intentional_glow else POV_INTENTIONAL_GLOW_INFO_FALSE
        self.lines = [
            "#VRML V2.0 utf8",
            "",
            "WorldInfo {",
            f'  title "{escape_vrml_string(title)}"',
            "  info [",
            f'    "{glow_info}"',
            "  ]",
            "}",
            'NavigationInfo { type ["EXAMINE", "ANY"] }',
            "",
        ]
        if self.options.include_comments:
            self.lines.extend(
                [
            f"# Generated by {APP_NAME} (pov2vrml_tk.py)",
                    "# Notes: POV-Ray CSG, includes, and render-only effects cannot be",
                    "# represented directly in VRML97; procedural pigments are baked as textures.",
                    "# POV radiosity is approximated with a display fill.",
                    "",
                ]
            )
        if self.scene.sky_background is not None:
            self.write_background(self.scene.sky_background)
        elif self.scene.background is not None:
            background = scene_display_color(self.scene.background, self.environment_lift)
            self.lines.append(f"Background {{ skyColor [{vec_fmt(background)}] }}")
            self.lines.append("")
        if self.scene.fog is not None:
            self.write_fog(self.scene.fog)
        if self.options.add_global_sun:
            self.write_global_sun_light()
        if self.options.add_camera_light:
            self.write_camera_light()
        if self.fill_amount > 0.0:
            self.write_scene_fill_light()
        if self.scene.camera is not None:
            self.write_camera(self.scene.camera)
        for light in self.scene.lights:
            self.write_light(light)
        material = Material()
        if self.scene.nodes:
            self.lines.extend(
                [
                    "Transform {",
                    "  scale 1 1 -1",
                    "  children [",
                ]
            )
            for node in self.scene.nodes:
                self.lines.extend(self.node_lines(node, material, 2))
                self.lines.append("")
            self.lines.extend(["  ]", "}", ""])
        else:
            self.lines.append("# No convertible geometry was found.")
        return "\n".join(self.lines).rstrip() + "\n"

    def warn_once(self, key: str, message: str) -> None:
        if key in self.writer_warning_keys:
            return
        self.writer_warning_keys.add(key)
        self.warnings.append(message)

    def write_scene_fill_light(self) -> None:
        color = scene_fill_color(self.scene.lighting)
        direction = pov_to_vrml_vector((0.0, -1.0, -0.25))
        self.lines.extend(
            [
                "# POV ambient/radiosity display fill approximation.",
                "DirectionalLight {",
                f"  direction {vec_fmt(direction)}",
                f"  color {vec_fmt(color)}",
                f"  intensity {fmt(self.fill_amount)}",
                f"  ambientIntensity {fmt(min(self.fill_amount * 0.35, 0.12))}",
                "}",
                "",
            ]
        )

    def write_background(self, background: SkyBackground) -> None:
        colors = [scene_display_color(color, self.environment_lift) for color in background.colors]
        self.lines.append("Background {")
        if background.angles:
            self.lines.append(f"  skyAngle [{' '.join(fmt(angle) for angle in background.angles)}]")
        self.lines.append("  skyColor [")
        for color in colors:
            self.lines.append(f"    {vec_fmt(color)}")
        self.lines.extend(["  ]", "}", ""])

    def write_global_sun_light(self) -> None:
        intensity = clamp(self.options.global_sun_intensity)
        direction = pov_to_vrml_vector((-0.35, -0.85, -0.4))
        self.lines.extend(
            [
                "# Optional global sun light.",
                "DEF POV_GLOBAL_SUN DirectionalLight {",
                f"  direction {vec_fmt(direction)}",
                "  color 1 0.96 0.88",
                f"  intensity {fmt(intensity)}",
                "  ambientIntensity 0.02",
                "}",
                "",
            ]
        )

    def write_camera_light(self) -> None:
        camera = self.scene.camera or Camera()
        direction = pov_to_vrml_vector(camera_forward(camera))
        location = camera_output_position(camera, self.options)
        intensity = clamp(self.options.camera_light_intensity)
        cutoff = clamp(camera_field_of_view(camera) * 0.85, 0.32, math.pi / 2.0)
        beam = clamp(cutoff * 0.55, 0.15, cutoff)
        self.lines.extend(
            [
                "# Optional light emitted from the initial camera view.",
                "DEF POV_CAMERA_LIGHT SpotLight {",
                f"  location {vec_fmt(location)}",
                f"  direction {vec_fmt(direction)}",
                "  color 1 0.98 0.92",
                f"  intensity {fmt(intensity)}",
                "  ambientIntensity 0",
                f"  beamWidth {fmt(beam)}",
                f"  cutOffAngle {fmt(cutoff)}",
                "}",
                "",
            ]
        )

    def write_camera(self, camera: Camera) -> None:
        axis, angle = camera_orientation(camera)
        fov = camera_field_of_view(camera)
        position = camera_output_position(camera, self.options)
        self.lines.extend(
            [
                "Viewpoint {",
                f"  position {vec_fmt(position)}",
                f"  orientation {vec_fmt(axis)} {fmt(angle)}",
                f"  fieldOfView {fmt(fov)}",
                '  description "POV camera"',
                "}",
                "",
            ]
        )

    def write_light(self, light: Light) -> None:
        location = pov_to_vrml_point(light.location)
        if light.parallel:
            target = light.point_at or (0.0, 0.0, 0.0)
            direction = pov_to_vrml_vector(v_norm(v_sub(target, light.location), (0.0, -1.0, 0.0)))
            self.lines.extend(
                [
                    "DirectionalLight {",
                    f"  direction {vec_fmt(direction)}",
                    f"  color {vec_fmt(light.color)}",
                    "  intensity 1",
                    "}",
                    "",
                ]
            )
        elif light.spotlight:
            target = light.point_at or (0.0, 0.0, 0.0)
            direction = pov_to_vrml_vector(v_norm(v_sub(target, light.location), (0.0, -1.0, 0.0)))
            self.lines.extend(
                [
                    "SpotLight {",
                    f"  location {vec_fmt(location)}",
                    f"  direction {vec_fmt(direction)}",
                    f"  color {vec_fmt(light.color)}",
                    f"  beamWidth {fmt(light.radius)}",
                    f"  cutOffAngle {fmt(max(light.radius, light.falloff))}",
                    "  intensity 1",
                    "}",
                    "",
                ]
            )
        else:
            self.lines.extend(
                [
                    "PointLight {",
                    f"  location {vec_fmt(location)}",
                    f"  color {vec_fmt(light.color)}",
                    "  intensity 1",
                    "}",
                    "",
                ]
            )

    def write_fog(self, fog: FogSettings) -> None:
        color = scene_display_color(fog.color, self.environment_lift)
        self.lines.extend(
            [
                "Fog {",
                f"  color {vec_fmt(color)}",
                f'  fogType "{fog.fog_type}"',
                f"  visibilityRange {fmt(fog.visibility_range)}",
                "}",
                "",
            ]
        )

    def node_lines(self, node: Node, inherited_material: Material, indent: int) -> list[str]:
        material = node.material or inherited_material
        if node.kind == "group":
            content: list[str] = [self.indent(indent) + "Group {", self.indent(indent + 1) + "children ["]
            for child in node.children:
                content.extend(self.node_lines(child, material, indent + 2))
            content.extend([self.indent(indent + 1) + "]", self.indent(indent) + "}"])
        else:
            content = self.shape_lines(node, material, indent)
        content = self.no_shadow_marker_lines(node, content)
        return self.wrap_ops(node.ops, content, indent)

    def no_shadow_marker_lines(self, node: Node, lines: list[str]) -> list[str]:
        if not node.no_shadow or not lines:
            return lines
        marker = f"{POV_NO_SHADOW_PREFIX}{self.next_no_shadow_id}"
        self.next_no_shadow_id += 1
        first = lines[0]
        leading = first[: len(first) - len(first.lstrip())]
        stripped = first.lstrip()
        if stripped.startswith("Shape {"):
            lines[0] = f"{leading}DEF {marker} Shape {stripped[len('Shape '):]}"
        elif stripped.startswith("Group {"):
            lines[0] = f"{leading}DEF {marker} Group {stripped[len('Group '):]}"
        return lines

    def shape_lines(self, node: Node, material: Material, indent: int) -> list[str]:
        geometry = self.geometry_lines(node, material, indent + 1)
        light_beam_cone = node_is_light_beam_cone(node, material)
        lines = [self.indent(indent) + "Shape {"]
        lines.extend(self.appearance_lines(material, indent + 1, light_beam_cone))
        lines.extend(geometry)
        lines.append(self.indent(indent) + "}")
        return lines

    def appearance_lines(self, material: Material, indent: int, light_beam_cone: bool = False) -> list[str]:
        emissive = material_emissive_with_fill(material, self.fill_amount, self.options)
        diffuse = material_output_diffuse(material, self.options)
        specular = material_output_specular(material, self.options)
        shininess = material_output_shininess(material, self.options)
        transparency = material_output_transparency(material, self.options, light_beam_cone)
        lines = [
            self.indent(indent) + "appearance Appearance {",
            self.indent(indent + 1) + "material Material {",
            self.indent(indent + 2) + f"diffuseColor {vec_fmt(diffuse)}",
            self.indent(indent + 2) + f"ambientIntensity {fmt(material.ambient)}",
            self.indent(indent + 2) + f"emissiveColor {vec_fmt(emissive)}",
            self.indent(indent + 2) + f"specularColor {vec_fmt(specular)}",
            self.indent(indent + 2) + f"shininess {fmt(shininess)}",
            self.indent(indent + 2) + f"transparency {fmt(transparency)}",
            self.indent(indent + 1) + "}",
        ]
        lines.extend(self.texture_lines(material, indent + 1, include_alpha=not light_beam_cone))
        lines.append(self.indent(indent) + "}")
        return lines

    def texture_lines(self, material: Material, indent: int, include_alpha: bool = True) -> list[str]:
        if material.image_texture is not None:
            if color_match_mode(self.options) and abs(material.diffuse_factor - 1.0) > 1e-6:
                self.warn_once(
                    f"image-diffuse-{material.image_texture.url}-{fmt(material.diffuse_factor)}",
                    "color-match mode keeps image_map pixels unchanged; finish diffuse cannot recolor external images",
                )
            return [
                self.indent(indent) + "texture ImageTexture {",
                self.indent(indent + 1) + f'url ["{escape_vrml_string(material.image_texture.url)}"]',
                self.indent(indent) + "}",
            ]
        if material.procedural_pigment is None or not self.options.bake_procedural_textures:
            return []
        size = max(2, min(512, int(self.options.procedural_texture_size)))
        if color_match_mode(self.options):
            texture_lift = 0.0
            color_scale = material_texture_color_scale(material, self.options)
            normal = None
            reflection_color = (0.0, 0.0, 0.0)
        else:
            texture_lift = material_texture_lift(material, self.fill_amount)
            color_scale = material_texture_color_scale(material, self.options)
            normal = material.normal_pattern
            reflection_color = (0.0, 0.0, 0.0)
        sample_domain = procedural_texture_sample_domain(material.procedural_pigment)
        signature = texture_signature(
            material.procedural_pigment,
            normal,
            size,
            texture_lift,
            color_scale,
            reflection_color,
            include_alpha,
            sample_domain,
        )
        if signature in self.texture_defs:
            return [self.indent(indent) + f"texture USE {self.texture_defs[signature]}"]
        name = f"POV_PROC_TEX_{self.next_texture_id}"
        self.next_texture_id += 1
        self.texture_defs[signature] = name
        baked = bake_procedural_texture(
            material.procedural_pigment,
            normal,
            size,
            texture_lift,
            color_scale,
            reflection_color,
            include_alpha,
            sample_domain,
        )
        lines = [
            self.indent(indent) + f"texture DEF {name} PixelTexture {{",
            self.indent(indent + 1) + f"image {baked.width} {baked.height} {baked.components}",
        ]
        for start in range(0, len(baked.pixels), 16):
            chunk = baked.pixels[start : start + 16]
            width = baked.components * 2
            lines.append(self.indent(indent + 2) + " ".join(f"0x{pixel:0{width}x}" for pixel in chunk))
        lines.append(self.indent(indent) + "}")
        return lines

    def geometry_lines(self, node: Node, material: Material, indent: int) -> list[str]:
        ind = self.indent(indent)
        if node.kind == "sphere":
            return [ind + f"geometry Sphere {{ radius {fmt(node.params.get('radius', 1.0))} }}"]
        if node.kind == "box":
            if material_has_baked_brick_texture(material, self.options) and material.procedural_pigment is not None:
                vertices, faces = make_box_mesh(node.params.get("size", (1.0, 1.0, 1.0)))
                uvs, uv_faces = generate_brick_uvs(vertices, faces, material.procedural_pigment)
                return self.indexed_face_set_lines(vertices, faces, indent, material, uvs, uv_faces)
            return [ind + f"geometry Box {{ size {vec_fmt(node.params.get('size', (1.0, 1.0, 1.0)))} }}"]
        if node.kind == "cylinder":
            return [
                ind + "geometry Cylinder {",
                self.indent(indent + 1) + f"radius {fmt(node.params.get('radius', 1.0))}",
                self.indent(indent + 1) + f"height {fmt(node.params.get('height', 1.0))}",
                self.indent(indent + 1) + f"top {'FALSE' if node.params.get('open') else 'TRUE'}",
                self.indent(indent + 1) + f"bottom {'FALSE' if node.params.get('open') else 'TRUE'}",
                ind + "}",
            ]
        if node.kind == "hollow_cylinder":
            vertices, faces = make_hollow_cylinder_mesh(
                node.params.get("height", 1.0),
                node.params.get("outer_radius", 1.0),
                node.params.get("inner_radius", 0.5),
                max(8, self.options.cone_segments),
                bool(node.params.get("open")),
            )
            return self.indexed_face_set_lines(vertices, faces, indent, material)
        if node.kind == "cone":
            vertices, faces = make_cone_mesh(
                node.params.get("height", 1.0),
                node.params.get("r1", 1.0),
                node.params.get("r2", 0.0),
                max(8, self.options.cone_segments),
                bool(node.params.get("open")),
            )
            return self.indexed_face_set_lines(vertices, faces, indent, material)
        if node.kind == "torus":
            vertices, faces = make_torus_mesh(
                node.params.get("major", 1.0),
                node.params.get("minor", 0.25),
                max(8, self.options.torus_major_segments),
                max(6, self.options.torus_minor_segments),
            )
            return self.indexed_face_set_lines(vertices, faces, indent, material)
        if node.kind == "plane":
            vertices, faces = make_plane_mesh(
                node.params.get("normal", (0.0, 1.0, 0.0)),
                node.params.get("distance", 0.0),
                self.options.plane_size,
            )
            return self.indexed_face_set_lines(vertices, faces, indent, material)
        if node.kind == "prism":
            vertices, faces = make_prism_mesh(
                node.params.get("height1", 0.0),
                node.params.get("height2", 1.0),
                node.params.get("points", []),
                bool(node.params.get("open")),
            )
            return self.indexed_face_set_lines(vertices, faces, indent, material)
        if node.kind == "indexed_faces":
            return self.indexed_face_set_lines(
                node.params.get("vertices", []),
                node.params.get("faces", []),
                indent,
                material,
                node.params.get("uvs"),
                node.params.get("uv_faces"),
            )
        return [ind + "# Unsupported geometry"]

    def indexed_face_set_lines(
        self,
        vertices: list[Vec3],
        faces: list[tuple[int, ...]],
        indent: int,
        material: Material,
        uvs: Optional[list[tuple[float, float]]] = None,
        uv_faces: Optional[list[tuple[int, ...]]] = None,
    ) -> list[str]:
        ind = self.indent(indent)
        lines = [ind + "geometry IndexedFaceSet {"]
        lines.append(self.indent(indent + 1) + "solid FALSE")
        lines.append(self.indent(indent + 1) + "creaseAngle 0.5")
        lines.append(self.indent(indent + 1) + "coord Coordinate {")
        lines.append(self.indent(indent + 2) + "point [")
        for vertex in vertices:
            lines.append(self.indent(indent + 3) + f"{vec_fmt(vertex)},")
        lines.append(self.indent(indent + 2) + "]")
        lines.append(self.indent(indent + 1) + "}")
        tex_coords: Optional[list[tuple[float, float]]] = None
        tex_faces: Optional[list[tuple[int, ...]]] = None
        if material.image_texture is not None or (
            material.procedural_pigment is not None and self.options.bake_procedural_textures
        ):
            if uvs:
                tex_coords = uvs
                tex_faces = uv_faces if uv_faces else faces
            elif material_has_baked_brick_texture(material, self.options) and material.procedural_pigment is not None:
                tex_coords, tex_faces = generate_brick_uvs(vertices, faces, material.procedural_pigment)
            else:
                tex_coords = generate_planar_uvs(vertices)
                tex_faces = faces
            lines.append(self.indent(indent + 1) + "texCoord TextureCoordinate {")
            lines.append(self.indent(indent + 2) + "point [")
            for uv in tex_coords:
                lines.append(self.indent(indent + 3) + f"{fmt(uv[0])} {fmt(uv[1])},")
            lines.append(self.indent(indent + 2) + "]")
            lines.append(self.indent(indent + 1) + "}")
        lines.append(self.indent(indent + 1) + "coordIndex [")
        for face in faces:
            valid_face = [idx for idx in face if 0 <= idx < len(vertices)]
            if len(valid_face) >= 3:
                lines.append(self.indent(indent + 2) + ", ".join(str(idx) for idx in valid_face) + ", -1,")
        lines.append(self.indent(indent + 1) + "]")
        if tex_coords is not None and tex_faces is not None:
            lines.append(self.indent(indent + 1) + "texCoordIndex [")
            for face in tex_faces:
                valid_face = [idx for idx in face if 0 <= idx < len(tex_coords)]
                if len(valid_face) >= 3:
                    lines.append(self.indent(indent + 2) + ", ".join(str(idx) for idx in valid_face) + ", -1,")
            lines.append(self.indent(indent + 1) + "]")
        lines.append(ind + "}")
        return lines

    def wrap_ops(self, ops: list[TransformOp], child_lines: list[str], indent: int) -> list[str]:
        lines = child_lines
        for op in ops:
            if op.kind == "translate" and v_len(op.value) < 1e-12:
                continue
            if op.kind == "scale" and all(abs(v - 1.0) < 1e-12 for v in op.value):
                continue
            if op.kind == "rotate" and abs(op.angle) < 1e-12:
                continue
            lines = self.wrap_single_op(op, lines, indent)
        return lines

    def wrap_single_op(self, op: TransformOp, child_lines: list[str], indent: int) -> list[str]:
        ind = self.indent(indent)
        prop = {
            "translate": f"translation {vec_fmt(op.value)}",
            "scale": f"scale {vec_fmt(op.value)}",
            "rotate": f"rotation {vec_fmt(op.value)} {fmt(op.angle)}",
        }[op.kind]
        lines = [ind + "Transform {", self.indent(indent + 1) + prop, self.indent(indent + 1) + "children ["]
        lines.extend(shift_indent(child_lines, 2))
        lines.extend([self.indent(indent + 1) + "]", ind + "}"])
        return lines

    @staticmethod
    def indent(level: int) -> str:
        return "  " * level


def shift_indent(lines: list[str], levels: int) -> list[str]:
    prefix = "  " * levels
    return [prefix + line if line else line for line in lines]


def generate_planar_uvs(vertices: list[Vec3]) -> list[tuple[float, float]]:
    if not vertices:
        return []
    mins = [min(vertex[axis] for vertex in vertices) for axis in range(3)]
    maxs = [max(vertex[axis] for vertex in vertices) for axis in range(3)]
    spans = [maxs[axis] - mins[axis] for axis in range(3)]
    axes = sorted(range(3), key=lambda axis: spans[axis], reverse=True)[:2]
    u_axis, v_axis = axes[0], axes[1]

    def coord(vertex: Vec3, axis: int) -> float:
        span = spans[axis]
        if span < 1e-9:
            return 0.0
        return (vertex[axis] - mins[axis]) / span

    return [(coord(vertex, u_axis), coord(vertex, v_axis)) for vertex in vertices]


def generate_brick_uvs(
    vertices: list[Vec3],
    faces: list[tuple[int, ...]],
    pigment: ProceduralPigment,
) -> tuple[list[tuple[float, float]], list[tuple[int, ...]]]:
    domain = brick_texture_domain(pigment)
    u_span = domain[0] if abs(domain[0]) > 1e-9 else 1.0
    v_span = domain[1] if abs(domain[1]) > 1e-9 else 1.0
    uvs: list[tuple[float, float]] = []
    uv_faces: list[tuple[int, ...]] = []

    for face in faces:
        valid_face = [idx for idx in face if 0 <= idx < len(vertices)]
        if len(valid_face) < 3:
            continue
        p0 = vertices[valid_face[0]]
        p1 = vertices[valid_face[1]]
        p2 = vertices[valid_face[2]]
        normal = v_cross(v_sub(p1, p0), v_sub(p2, p0))
        dominant_axis = max(range(3), key=lambda axis: abs(normal[axis]))
        if dominant_axis == 0:
            u_axis, v_axis = 2, 1
        elif dominant_axis == 1:
            u_axis, v_axis = 0, 2
        else:
            u_axis, v_axis = 0, 1

        uv_face: list[int] = []
        for vertex_idx in valid_face:
            vertex = vertices[vertex_idx]
            uv_face.append(len(uvs))
            uvs.append((vertex[u_axis] / u_span, vertex[v_axis] / v_span))
        uv_faces.append(tuple(uv_face))

    return uvs, uv_faces


def node_axis_aligned_box_bounds(node: Node) -> Optional[tuple[Vec3, Vec3]]:
    if node.kind != "box":
        return None
    mins = node.params.get("min")
    maxs = node.params.get("max")
    if not (is_vec3(mins) and is_vec3(maxs)):
        return None
    return mins, maxs


def node_axis_aligned_cylinder_info(node: Node) -> Optional[dict[str, Any]]:
    if node.kind != "cylinder":
        return None
    p1 = node.params.get("p1")
    p2 = node.params.get("p2")
    radius = float(node.params.get("radius", 0.0))
    if not (is_vec3(p1) and is_vec3(p2)) or radius <= 0.0:
        return None
    varying = [axis for axis in range(3) if abs(p2[axis] - p1[axis]) > 1e-8]
    fixed = [axis for axis in range(3) if abs(p2[axis] - p1[axis]) <= 1e-8]
    if len(varying) != 1 or len(fixed) != 2:
        return None
    axis = varying[0]
    center = [0.0, 0.0, 0.0]
    for idx in range(3):
        center[idx] = (p1[idx] + p2[idx]) / 2.0
    for idx in fixed:
        center[idx] = p1[idx]
    return {
        "kind": "cylinder",
        "axis": axis,
        "center": tuple(center),
        "radius": radius,
        "min_axis": min(p1[axis], p2[axis]),
        "max_axis": max(p1[axis], p2[axis]),
    }


def node_axis_aligned_hollow_cylinder_info(node: Node) -> Optional[dict[str, Any]]:
    if node.kind != "hollow_cylinder":
        return None
    outer_radius = float(node.params.get("outer_radius", 0.0))
    inner_radius = float(node.params.get("inner_radius", 0.0))
    if inner_radius <= 0.0 or outer_radius <= inner_radius:
        return None
    axis = node.params.get("axis")
    center = node.params.get("center")
    min_axis = node.params.get("min_axis")
    max_axis = node.params.get("max_axis")
    if not isinstance(axis, int) or axis not in (0, 1, 2) or not is_vec3(center):
        p1 = node.params.get("p1")
        p2 = node.params.get("p2")
        if not (is_vec3(p1) and is_vec3(p2)):
            return None
        varying = [idx for idx in range(3) if abs(p2[idx] - p1[idx]) > 1e-8]
        fixed = [idx for idx in range(3) if abs(p2[idx] - p1[idx]) <= 1e-8]
        if len(varying) != 1 or len(fixed) != 2:
            return None
        axis = varying[0]
        center_values = [(p1[idx] + p2[idx]) / 2.0 for idx in range(3)]
        for idx in fixed:
            center_values[idx] = p1[idx]
        center = (center_values[0], center_values[1], center_values[2])
        min_axis = min(p1[axis], p2[axis])
        max_axis = max(p1[axis], p2[axis])
    if not isinstance(min_axis, (int, float)) or not isinstance(max_axis, (int, float)):
        return None
    return {
        "kind": "hollow_cylinder",
        "axis": axis,
        "center": center,
        "outer_radius": outer_radius,
        "inner_radius": inner_radius,
        "min_axis": min(float(min_axis), float(max_axis)),
        "max_axis": max(float(min_axis), float(max_axis)),
    }


def is_vec3(value: Any) -> bool:
    return isinstance(value, tuple) and len(value) == 3 and all(isinstance(v, (int, float)) for v in value)


def collect_axis_aligned_cutters(node: Node, cutters: list[dict[str, Any]]) -> None:
    box_bounds = node_axis_aligned_box_bounds(node)
    if box_bounds is not None:
        cutters.append({"kind": "box", "min": box_bounds[0], "max": box_bounds[1]})
        return
    cylinder = node_axis_aligned_cylinder_info(node)
    if cylinder is not None:
        cutters.append(cylinder)
        return
    if node.kind == "group":
        for child in node.children:
            collect_axis_aligned_cutters(child, cutters)


def node_bounds_volume(node: Node) -> float:
    bounds = node_axis_aligned_bounds(node)
    if bounds is None:
        return float("inf")
    mins, maxs = bounds
    return max(0.0, maxs[0] - mins[0]) * max(0.0, maxs[1] - mins[1]) * max(0.0, maxs[2] - mins[2])


def node_axis_aligned_bounds(node: Node) -> Optional[tuple[Vec3, Vec3]]:
    box_bounds = node_axis_aligned_box_bounds(node)
    if box_bounds is not None:
        return box_bounds
    cylinder = node_axis_aligned_cylinder_info(node)
    if cylinder is not None:
        axis = int(cylinder["axis"])
        center = cylinder["center"]
        radius = float(cylinder["radius"])
        mins = [center[0] - radius, center[1] - radius, center[2] - radius]
        maxs = [center[0] + radius, center[1] + radius, center[2] + radius]
        mins[axis] = float(cylinder["min_axis"])
        maxs[axis] = float(cylinder["max_axis"])
        return tuple(mins), tuple(maxs)  # type: ignore[return-value]
    hollow = node_axis_aligned_hollow_cylinder_info(node)
    if hollow is not None:
        axis = int(hollow["axis"])
        center = hollow["center"]
        radius = float(hollow["outer_radius"])
        mins = [center[0] - radius, center[1] - radius, center[2] - radius]
        maxs = [center[0] + radius, center[1] + radius, center[2] + radius]
        mins[axis] = float(hollow["min_axis"])
        maxs[axis] = float(hollow["max_axis"])
        return tuple(mins), tuple(maxs)  # type: ignore[return-value]
    if node.kind == "group":
        child_bounds = [node_axis_aligned_bounds(child) for child in node.children]
        child_bounds = [bounds for bounds in child_bounds if bounds is not None]
        if not child_bounds:
            return None
        mins = tuple(min(bounds[0][axis] for bounds in child_bounds) for axis in range(3))
        maxs = tuple(max(bounds[1][axis] for bounds in child_bounds) for axis in range(3))
        return mins, maxs  # type: ignore[return-value]
    return None


def make_axis_aligned_box_cutout_mesh(
    box_min: Vec3,
    box_max: Vec3,
    cutters: list[dict[str, Any]],
    circle_steps: int = 8,
    max_cells: int = 250_000,
) -> tuple[list[Vec3], list[tuple[int, ...]]]:
    steps = max(2, int(circle_steps))
    cell_budget = max(1, int(max_cells))
    while True:
        axis_values = collect_axis_aligned_cell_breakpoints(box_min, box_max, cutters, steps)
        if axis_aligned_cell_count(axis_values) <= cell_budget or steps <= 2:
            break
        steps = max(2, steps - 1)

    def is_solid(point: Vec3) -> bool:
        return not any(point_inside_axis_aligned_cutter(cutter, point) for cutter in cutters)

    return make_axis_aligned_cell_boundary_mesh(axis_values, is_solid)


def make_axis_aligned_box_plane_intersection_mesh(
    box_min: Vec3,
    box_max: Vec3,
    planes: list[dict[str, Any]],
) -> tuple[list[Vec3], list[tuple[int, ...]]]:
    halfspaces: list[tuple[Vec3, float]] = [
        ((1.0, 0.0, 0.0), float(box_max[0])),
        ((-1.0, 0.0, 0.0), -float(box_min[0])),
        ((0.0, 1.0, 0.0), float(box_max[1])),
        ((0.0, -1.0, 0.0), -float(box_min[1])),
        ((0.0, 0.0, 1.0), float(box_max[2])),
        ((0.0, 0.0, -1.0), -float(box_min[2])),
    ]
    for plane in planes:
        normal = plane.get("normal")
        distance = plane.get("distance")
        if not is_vec3(normal) or not isinstance(distance, (int, float)) or v_len(normal) < 1e-12:
            return [], []
        halfspaces.append((normal, float(distance)))

    vertices = convex_halfspace_vertices(halfspaces)
    if len(vertices) < 4:
        return [], []

    faces: list[tuple[int, ...]] = []
    seen_faces: set[tuple[int, ...]] = set()
    for normal, distance in halfspaces:
        face = convex_halfspace_face(vertices, normal, distance)
        if len(set(face)) < 3:
            continue
        key = tuple(sorted(face))
        if key in seen_faces:
            continue
        seen_faces.add(key)
        faces.append(face)
    return vertices, faces


def convex_halfspace_vertices(halfspaces: list[tuple[Vec3, float]]) -> list[Vec3]:
    vertices: list[Vec3] = []
    vertex_index: set[tuple[float, float, float]] = set()
    count = len(halfspaces)
    for i in range(count - 2):
        for j in range(i + 1, count - 1):
            for k in range(j + 1, count):
                point = intersect_three_planes(halfspaces[i], halfspaces[j], halfspaces[k])
                if point is None or not point_inside_halfspaces(point, halfspaces):
                    continue
                key = tuple(round(coord, 8) for coord in point)
                if key in vertex_index:
                    continue
                vertex_index.add(key)
                vertices.append(point)
    return vertices


def intersect_three_planes(
    first: tuple[Vec3, float],
    second: tuple[Vec3, float],
    third: tuple[Vec3, float],
) -> Optional[Vec3]:
    n1, d1 = first
    n2, d2 = second
    n3, d3 = third
    n2_cross_n3 = v_cross(n2, n3)
    denom = v_dot(n1, n2_cross_n3)
    if abs(denom) < 1e-10:
        return None
    numerator = v_add(
        v_add(v_mul(n2_cross_n3, d1), v_mul(v_cross(n3, n1), d2)),
        v_mul(v_cross(n1, n2), d3),
    )
    return v_mul(numerator, 1.0 / denom)


def point_inside_halfspaces(point: Vec3, halfspaces: list[tuple[Vec3, float]]) -> bool:
    return all(v_dot(normal, point) <= distance + 1e-7 for normal, distance in halfspaces)


def convex_halfspace_face(vertices: list[Vec3], normal: Vec3, distance: float) -> tuple[int, ...]:
    face_indices = [
        index
        for index, vertex in enumerate(vertices)
        if abs(v_dot(normal, vertex) - distance) <= 1e-6
    ]
    if len(face_indices) < 3:
        return ()
    n = v_norm(normal)
    center = (
        sum(vertices[index][0] for index in face_indices) / len(face_indices),
        sum(vertices[index][1] for index in face_indices) / len(face_indices),
        sum(vertices[index][2] for index in face_indices) / len(face_indices),
    )
    helper = (1.0, 0.0, 0.0) if abs(n[0]) < 0.9 else (0.0, 0.0, 1.0)
    u_axis = v_norm(v_cross(n, helper))
    v_axis = v_norm(v_cross(n, u_axis))

    def face_angle(index: int) -> float:
        offset = v_sub(vertices[index], center)
        return math.atan2(v_dot(offset, v_axis), v_dot(offset, u_axis))

    ordered = sorted(face_indices, key=face_angle)
    face_normal = polygon_face_normal([vertices[index] for index in ordered])
    if v_len(face_normal) < 1e-12:
        return ()
    if v_dot(face_normal, n) < 0.0:
        ordered.reverse()
    return tuple(ordered)


def polygon_face_normal(points: list[Vec3]) -> Vec3:
    if len(points) < 3:
        return (0.0, 0.0, 0.0)
    origin = points[0]
    for index in range(1, len(points) - 1):
        normal = v_cross(v_sub(points[index], origin), v_sub(points[index + 1], origin))
        if v_len(normal) >= 1e-12:
            return normal
    return (0.0, 0.0, 0.0)


def axis_aligned_cell_count(axis_values: list[list[float]]) -> int:
    count = 1
    for values in axis_values:
        count *= max(0, len(values) - 1)
    return count


def make_axis_aligned_hollow_cylinder_box_intersection_mesh(
    cylinder: dict[str, Any],
    box_min: Vec3,
    box_max: Vec3,
    segments: int,
) -> tuple[list[Vec3], list[tuple[int, ...]]]:
    axis_values = collect_axis_aligned_cell_breakpoints(box_min, box_max, [cylinder], max(8, segments // 2))

    def is_solid(point: Vec3) -> bool:
        return point_inside_axis_aligned_hollow_cylinder(cylinder, point)

    return make_axis_aligned_cell_boundary_mesh(axis_values, is_solid)


def collect_axis_aligned_cell_breakpoints(
    box_min: Vec3,
    box_max: Vec3,
    shapes: list[dict[str, Any]],
    circle_steps: int = 24,
) -> list[list[float]]:
    values: list[list[float]] = [[float(box_min[axis]), float(box_max[axis])] for axis in range(3)]

    def add(axis: int, raw_value: float) -> None:
        low = float(box_min[axis])
        high = float(box_max[axis])
        if raw_value < low - 1e-8 or raw_value > high + 1e-8:
            return
        values[axis].append(max(low, min(high, raw_value)))

    for shape in shapes:
        if shape["kind"] == "box":
            for axis in range(3):
                add(axis, float(shape["min"][axis]))
                add(axis, float(shape["max"][axis]))
            continue
        if shape["kind"] not in {"cylinder", "hollow_cylinder"}:
            continue
        axis = int(shape["axis"])
        add(axis, float(shape["min_axis"]))
        add(axis, float(shape["max_axis"]))
        center = shape["center"]
        radii = [float(shape["radius"])] if shape["kind"] == "cylinder" else [
            float(shape["inner_radius"]),
            float(shape["outer_radius"]),
        ]
        for profile_axis in range(3):
            if profile_axis == axis:
                continue
            for radius in radii:
                for idx in range(-circle_steps, circle_steps + 1):
                    add(profile_axis, float(center[profile_axis]) + radius * idx / circle_steps)

    return [sorted(set(round(value, 8) for value in axis_values)) for axis_values in values]


def make_axis_aligned_cell_boundary_mesh(
    axis_values: list[list[float]],
    is_solid: Callable[[Vec3], bool],
) -> tuple[list[Vec3], list[tuple[int, ...]]]:
    vertices: list[Vec3] = []
    faces: list[tuple[int, ...]] = []
    vertex_index: dict[tuple[float, float, float], int] = {}

    def add_vertex(point: Vec3) -> int:
        key = tuple(round(coord, 8) for coord in point)
        if key not in vertex_index:
            vertex_index[key] = len(vertices)
            vertices.append(point)
        return vertex_index[key]

    cell_counts = tuple(len(values) - 1 for values in axis_values)
    if any(count <= 0 for count in cell_counts):
        return [], []
    solid_cells: set[tuple[int, int, int]] = set()
    for ix in range(cell_counts[0]):
        if axis_values[0][ix + 1] - axis_values[0][ix] < 1e-9:
            continue
        for iy in range(cell_counts[1]):
            if axis_values[1][iy + 1] - axis_values[1][iy] < 1e-9:
                continue
            for iz in range(cell_counts[2]):
                if axis_values[2][iz + 1] - axis_values[2][iz] < 1e-9:
                    continue
                midpoint = (
                    (axis_values[0][ix] + axis_values[0][ix + 1]) / 2.0,
                    (axis_values[1][iy] + axis_values[1][iy + 1]) / 2.0,
                    (axis_values[2][iz] + axis_values[2][iz + 1]) / 2.0,
                )
                if is_solid(midpoint):
                    solid_cells.add((ix, iy, iz))

    for cell in sorted(solid_cells):
        for axis in range(3):
            for direction in (-1, 1):
                neighbor = list(cell)
                neighbor[axis] += direction
                if (
                    0 <= neighbor[axis] < cell_counts[axis]
                    and tuple(neighbor) in solid_cells
                ):
                    continue
                face = make_axis_aligned_cell_face(axis_values, cell, axis, direction, add_vertex)
                if len(set(face)) >= 3:
                    faces.append(face)
    return vertices, faces


def make_axis_aligned_cell_face(
    axis_values: list[list[float]],
    cell: tuple[int, int, int],
    axis: int,
    direction: int,
    add_vertex: Callable[[Vec3], int],
) -> tuple[int, ...]:
    other_axes = [idx for idx in range(3) if idx != axis]
    u_axis, v_axis = other_axes
    fixed = axis_values[axis][cell[axis] + (1 if direction > 0 else 0)]
    u0 = axis_values[u_axis][cell[u_axis]]
    u1 = axis_values[u_axis][cell[u_axis] + 1]
    v0 = axis_values[v_axis][cell[v_axis]]
    v1 = axis_values[v_axis][cell[v_axis] + 1]
    points: list[Vec3] = []
    for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1)):
        point = [0.0, 0.0, 0.0]
        point[axis] = fixed
        point[u_axis] = u
        point[v_axis] = v
        points.append((point[0], point[1], point[2]))
    normal = v_cross(v_sub(points[1], points[0]), v_sub(points[2], points[0]))
    expected = [0.0, 0.0, 0.0]
    expected[axis] = float(direction)
    if v_dot(normal, (expected[0], expected[1], expected[2])) < 0.0:
        points.reverse()
    return tuple(add_vertex(point) for point in points)


def point_inside_axis_aligned_cutter(cutter: dict[str, Any], point: Vec3) -> bool:
    epsilon = 1e-8
    if cutter["kind"] == "box":
        return all(
            float(cutter["min"][axis]) - epsilon <= point[axis] <= float(cutter["max"][axis]) + epsilon
            for axis in range(3)
        )
    if cutter["kind"] == "cylinder":
        axis = int(cutter["axis"])
        if not (float(cutter["min_axis"]) - epsilon <= point[axis] <= float(cutter["max_axis"]) + epsilon):
            return False
        center = cutter["center"]
        profile_axes = [idx for idx in range(3) if idx != axis]
        du = point[profile_axes[0]] - float(center[profile_axes[0]])
        dv = point[profile_axes[1]] - float(center[profile_axes[1]])
        radius = float(cutter["radius"])
        return du * du + dv * dv <= radius * radius + epsilon
    return False


def point_inside_axis_aligned_hollow_cylinder(cylinder: dict[str, Any], point: Vec3) -> bool:
    epsilon = 1e-8
    axis = int(cylinder["axis"])
    if not (float(cylinder["min_axis"]) - epsilon <= point[axis] <= float(cylinder["max_axis"]) + epsilon):
        return False
    center = cylinder["center"]
    profile_axes = [idx for idx in range(3) if idx != axis]
    du = point[profile_axes[0]] - float(center[profile_axes[0]])
    dv = point[profile_axes[1]] - float(center[profile_axes[1]])
    distance_sq = du * du + dv * dv
    inner = float(cylinder["inner_radius"])
    outer = float(cylinder["outer_radius"])
    return inner * inner - epsilon <= distance_sq <= outer * outer + epsilon


def make_axis_aligned_cylinder_box_intersection_mesh(
    cylinder: dict[str, Any],
    box_min: Vec3,
    box_max: Vec3,
    segments: int,
) -> tuple[list[Vec3], list[tuple[int, ...]]]:
    axis = int(cylinder["axis"])
    profile_axes = [idx for idx in range(3) if idx != axis]
    u_axis, v_axis = profile_axes
    lo = max(float(cylinder["min_axis"]), box_min[axis])
    hi = min(float(cylinder["max_axis"]), box_max[axis])
    if hi - lo < 1e-9:
        return [], []

    center = cylinder["center"]
    radius = float(cylinder["radius"])
    polygon = [
        (
            float(center[u_axis]) + math.cos(2.0 * math.pi * idx / segments) * radius,
            float(center[v_axis]) + math.sin(2.0 * math.pi * idx / segments) * radius,
        )
        for idx in range(segments)
    ]
    polygon = clip_polygon_to_rect(
        polygon,
        box_min[u_axis],
        box_max[u_axis],
        box_min[v_axis],
        box_max[v_axis],
    )
    if len(polygon) < 3:
        return [], []

    vertices: list[Vec3] = []
    for axis_value in (lo, hi):
        for u, v in polygon:
            point = [0.0, 0.0, 0.0]
            point[axis] = axis_value
            point[u_axis] = u
            point[v_axis] = v
            vertices.append((point[0], point[1], point[2]))

    count = len(polygon)
    faces: list[tuple[int, ...]] = [tuple(reversed(range(count))), tuple(range(count, count * 2))]
    for idx in range(count):
        nxt = (idx + 1) % count
        faces.append((idx, nxt, count + nxt, count + idx))
    return vertices, faces


def clip_polygon_to_rect(
    polygon: list[tuple[float, float]],
    min_u: float,
    max_u: float,
    min_v: float,
    max_v: float,
) -> list[tuple[float, float]]:
    clipped = polygon
    clipped = clip_polygon_half_plane(clipped, 0, min_u, keep_greater=True)
    clipped = clip_polygon_half_plane(clipped, 0, max_u, keep_greater=False)
    clipped = clip_polygon_half_plane(clipped, 1, min_v, keep_greater=True)
    clipped = clip_polygon_half_plane(clipped, 1, max_v, keep_greater=False)
    return clipped


def clip_polygon_half_plane(
    polygon: list[tuple[float, float]],
    axis: int,
    limit: float,
    keep_greater: bool,
) -> list[tuple[float, float]]:
    if not polygon:
        return []

    def inside(point: tuple[float, float]) -> bool:
        value = point[axis]
        return value >= limit - 1e-9 if keep_greater else value <= limit + 1e-9

    def intersection(start: tuple[float, float], end: tuple[float, float]) -> tuple[float, float]:
        start_value = start[axis]
        end_value = end[axis]
        denom = end_value - start_value
        if abs(denom) < 1e-12:
            return end
        t = (limit - start_value) / denom
        return (start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t)

    output: list[tuple[float, float]] = []
    previous = polygon[-1]
    previous_inside = inside(previous)
    for current in polygon:
        current_inside = inside(current)
        if current_inside:
            if not previous_inside:
                output.append(intersection(previous, current))
            output.append(current)
        elif previous_inside:
            output.append(intersection(previous, current))
        previous = current
        previous_inside = current_inside
    return dedupe_polygon_points(output)


def dedupe_polygon_points(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    deduped: list[tuple[float, float]] = []
    for point in points:
        if not deduped or math.hypot(point[0] - deduped[-1][0], point[1] - deduped[-1][1]) > 1e-8:
            deduped.append(point)
    if len(deduped) > 1 and math.hypot(deduped[0][0] - deduped[-1][0], deduped[0][1] - deduped[-1][1]) <= 1e-8:
        deduped.pop()
    return deduped


def make_sphere_sweep_mesh(
    points: list[Vec3],
    radii: list[float],
    segments: int,
) -> tuple[list[Vec3], list[tuple[int, ...]]]:
    if len(points) < 2:
        return [], []
    radii = [max(0.0, radii[idx] if idx < len(radii) else radii[-1] if radii else 0.1) for idx in range(len(points))]
    vertices: list[Vec3] = []
    for idx, point in enumerate(points):
        if idx == 0:
            tangent = v_sub(points[1], point)
        elif idx == len(points) - 1:
            tangent = v_sub(point, points[idx - 1])
        else:
            tangent = v_sub(points[idx + 1], points[idx - 1])
        x_axis, _, z_axis = basis_from_y(tangent)
        radius = radii[idx]
        for segment in range(segments):
            angle = 2.0 * math.pi * segment / segments
            offset = v_add(v_mul(x_axis, math.cos(angle) * radius), v_mul(z_axis, math.sin(angle) * radius))
            vertices.append(v_add(point, offset))

    faces: list[tuple[int, ...]] = []
    for ring in range(len(points) - 1):
        base = ring * segments
        next_base = (ring + 1) * segments
        for segment in range(segments):
            nxt = (segment + 1) % segments
            faces.append((base + segment, base + nxt, next_base + nxt, next_base + segment))

    first_center = len(vertices)
    vertices.append(points[0])
    for segment in range(segments):
        faces.append((first_center, segment, (segment + 1) % segments))
    last_center = len(vertices)
    vertices.append(points[-1])
    last_base = (len(points) - 1) * segments
    for segment in range(segments):
        faces.append((last_center, last_base + (segment + 1) % segments, last_base + segment))
    return vertices, faces


def signed_power(value: float, exponent: float) -> float:
    if abs(value) < 1e-12:
        return 0.0
    return math.copysign(abs(value) ** exponent, value)


def make_superellipsoid_mesh(
    e1: float,
    e2: float,
    longitude_segments: int,
    latitude_segments: int,
) -> tuple[list[Vec3], list[tuple[int, ...]]]:
    e1 = max(0.05, min(5.0, abs(e1)))
    e2 = max(0.05, min(5.0, abs(e2)))
    vertices: list[Vec3] = []
    for lat in range(latitude_segments + 1):
        eta = -math.pi / 2.0 + math.pi * lat / latitude_segments
        cos_eta = signed_power(math.cos(eta), e1)
        y = signed_power(math.sin(eta), e1)
        for lon in range(longitude_segments):
            omega = -math.pi + 2.0 * math.pi * lon / longitude_segments
            x = cos_eta * signed_power(math.cos(omega), e2)
            z = cos_eta * signed_power(math.sin(omega), e2)
            vertices.append((x, y, z))

    faces: list[tuple[int, ...]] = []
    for lat in range(latitude_segments):
        row = lat * longitude_segments
        next_row = (lat + 1) * longitude_segments
        for lon in range(longitude_segments):
            nxt = (lon + 1) % longitude_segments
            if lat == 0:
                faces.append((row + lon, next_row + lon, next_row + nxt))
            elif lat == latitude_segments - 1:
                faces.append((row + lon, row + nxt, next_row + lon))
            else:
                faces.append((row + lon, row + nxt, next_row + nxt, next_row + lon))
    return vertices, faces


def make_polygon_mesh(points: list[tuple[float, float]]) -> tuple[list[Vec3], list[tuple[int, ...]]]:
    points = dedupe_polygon_points(points)
    if len(points) < 3:
        return [], []
    vertices = [(x, y, 0.0) for x, y in points]
    return vertices, [tuple(range(len(vertices)))]


def make_box_mesh(size: Vec3) -> tuple[list[Vec3], list[tuple[int, ...]]]:
    half_x = abs(float(size[0])) / 2.0
    half_y = abs(float(size[1])) / 2.0
    half_z = abs(float(size[2])) / 2.0
    vertices = [
        (-half_x, -half_y, -half_z),
        (half_x, -half_y, -half_z),
        (half_x, half_y, -half_z),
        (-half_x, half_y, -half_z),
        (-half_x, -half_y, half_z),
        (half_x, -half_y, half_z),
        (half_x, half_y, half_z),
        (-half_x, half_y, half_z),
    ]
    faces = [
        (0, 1, 2, 3),
        (5, 4, 7, 6),
        (4, 0, 3, 7),
        (1, 5, 6, 2),
        (4, 5, 1, 0),
        (3, 2, 6, 7),
    ]
    return vertices, faces


def make_cone_mesh(height: float, r1: float, r2: float, segments: int, open_ended: bool) -> tuple[list[Vec3], list[tuple[int, ...]]]:
    half = height / 2.0
    vertices: list[Vec3] = []
    for y, radius in [(-half, r1), (half, r2)]:
        for idx in range(segments):
            angle = 2.0 * math.pi * idx / segments
            vertices.append((math.cos(angle) * radius, y, math.sin(angle) * radius))
    faces: list[tuple[int, ...]] = []
    for idx in range(segments):
        nxt = (idx + 1) % segments
        faces.append((idx, nxt, segments + nxt, segments + idx))
    if not open_ended:
        if r1 > 1e-12:
            center = len(vertices)
            vertices.append((0.0, -half, 0.0))
            for idx in range(segments):
                faces.append((center, (idx + 1) % segments, idx))
        if r2 > 1e-12:
            center = len(vertices)
            vertices.append((0.0, half, 0.0))
            for idx in range(segments):
                faces.append((center, segments + idx, segments + (idx + 1) % segments))
    return vertices, faces


def make_hollow_cylinder_mesh(
    height: float,
    outer_radius: float,
    inner_radius: float,
    segments: int,
    open_ended: bool,
) -> tuple[list[Vec3], list[tuple[int, ...]]]:
    half = height / 2.0
    vertices: list[Vec3] = []
    for y_pos in (-half, half):
        for radius in (outer_radius, inner_radius):
            for idx in range(segments):
                angle = 2.0 * math.pi * idx / segments
                vertices.append((math.cos(angle) * radius, y_pos, math.sin(angle) * radius))
    bottom_outer = 0
    bottom_inner = segments
    top_outer = segments * 2
    top_inner = segments * 3
    faces: list[tuple[int, ...]] = []
    for idx in range(segments):
        nxt = (idx + 1) % segments
        faces.append((bottom_outer + idx, bottom_outer + nxt, top_outer + nxt, top_outer + idx))
        faces.append((bottom_inner + nxt, bottom_inner + idx, top_inner + idx, top_inner + nxt))
        if not open_ended:
            faces.append((top_inner + idx, top_inner + nxt, top_outer + nxt, top_outer + idx))
            faces.append((bottom_inner + nxt, bottom_inner + idx, bottom_outer + idx, bottom_outer + nxt))
    return vertices, faces


def make_disc_mesh(
    center: Vec3,
    normal: Vec3,
    radius: float,
    inner_radius: float,
    segments: int,
) -> tuple[list[Vec3], list[tuple[int, ...]]]:
    n = v_norm(normal)
    helper = (1.0, 0.0, 0.0) if abs(n[0]) < 0.9 else (0.0, 0.0, 1.0)
    u = v_norm(v_cross(n, helper))
    v = v_norm(v_cross(n, u))

    def point(rad: float, idx: int) -> Vec3:
        angle = 2.0 * math.pi * idx / segments
        return v_add(center, v_add(v_mul(u, math.cos(angle) * rad), v_mul(v, math.sin(angle) * rad)))

    if inner_radius > 1e-10 and inner_radius < radius:
        vertices = [point(radius, idx) for idx in range(segments)] + [point(inner_radius, idx) for idx in range(segments)]
        faces = []
        for idx in range(segments):
            nxt = (idx + 1) % segments
            faces.append((idx, nxt, segments + nxt, segments + idx))
        return vertices, faces
    vertices = [center] + [point(radius, idx) for idx in range(segments)]
    faces = [(0, idx + 1, (idx + 1) % segments + 1) for idx in range(segments)]
    return vertices, faces


def make_prism_mesh(
    height1: float,
    height2: float,
    points: list[tuple[float, float]],
    open_ended: bool,
) -> tuple[list[Vec3], list[tuple[int, ...]]]:
    profile: list[tuple[float, float]] = []
    for point in points:
        if profile and math.hypot(point[0] - profile[-1][0], point[1] - profile[-1][1]) < 1e-9:
            continue
        profile.append(point)
    if len(profile) >= 2 and math.hypot(profile[0][0] - profile[-1][0], profile[0][1] - profile[-1][1]) < 1e-9:
        profile.pop()
    if len(profile) < 3 or abs(height2 - height1) < 1e-9:
        return [], []

    area = 0.0
    for current, nxt in zip(profile, profile[1:] + profile[:1]):
        area += current[0] * nxt[1] - nxt[0] * current[1]
    if abs(area) < 1e-9:
        return [], []

    vertices: list[Vec3] = [(x, height1, z) for x, z in profile]
    vertices.extend((x, height2, z) for x, z in profile)

    count = len(profile)
    faces: list[tuple[int, ...]] = []
    sweep_sign = 1 if height2 >= height1 else -1
    profile_normal_sign = -1 if area > 0 else 1

    if not open_ended:
        start_face = list(range(count))
        end_face = list(range(count, count * 2))
        if profile_normal_sign != -sweep_sign:
            start_face.reverse()
        if profile_normal_sign != sweep_sign:
            end_face.reverse()
        faces.append(tuple(start_face))
        faces.append(tuple(end_face))

    side_forward = (area < 0) == (sweep_sign > 0)
    for i in range(count):
        j = (i + 1) % count
        if side_forward:
            faces.append((i, j, j + count, i + count))
        else:
            faces.append((i, i + count, j + count, j))
    return vertices, faces


def make_torus_mesh(major: float, minor: float, major_segments: int, minor_segments: int) -> tuple[list[Vec3], list[tuple[int, ...]]]:
    vertices: list[Vec3] = []
    faces: list[tuple[int, int, int, int]] = []
    for i in range(major_segments):
        theta = 2.0 * math.pi * i / major_segments
        for j in range(minor_segments):
            phi = 2.0 * math.pi * j / minor_segments
            x = (major + minor * math.cos(phi)) * math.cos(theta)
            y = minor * math.sin(phi)
            z = (major + minor * math.cos(phi)) * math.sin(theta)
            vertices.append((x, y, z))
    for i in range(major_segments):
        ni = (i + 1) % major_segments
        for j in range(minor_segments):
            nj = (j + 1) % minor_segments
            faces.append(
                (
                    i * minor_segments + j,
                    ni * minor_segments + j,
                    ni * minor_segments + nj,
                    i * minor_segments + nj,
                )
            )
    return vertices, faces


def make_plane_mesh(normal: Vec3, distance: float, size: float) -> tuple[list[Vec3], list[tuple[int, int, int, int]]]:
    length_sq = v_dot(normal, normal)
    n = v_norm(normal)
    center = v_mul(normal, distance / length_sq) if length_sq >= 1e-12 else (0.0, 0.0, 0.0)
    helper = (1.0, 0.0, 0.0) if abs(n[0]) < 0.9 else (0.0, 0.0, 1.0)
    u = v_norm(v_cross(n, helper))
    v = v_norm(v_cross(n, u))
    half = size / 2.0
    vertices = [
        v_add(center, v_add(v_mul(u, -half), v_mul(v, -half))),
        v_add(center, v_add(v_mul(u, half), v_mul(v, -half))),
        v_add(center, v_add(v_mul(u, half), v_mul(v, half))),
        v_add(center, v_add(v_mul(u, -half), v_mul(v, half))),
    ]
    return vertices, [(0, 1, 2, 3)]


def convert_pov_to_vrml(
    text: str,
    source_name: str = "<memory>",
    options: Optional[ConvertOptions] = None,
) -> tuple[str, list[str]]:
    options = options or ConvertOptions()
    preprocess_warnings: list[str] = []
    parser_input: str | list[Token] = text
    if options.expand_macros:
        expander = PovMacroExpander(text, source_name, options)
        expanded_tokens, preprocess_warnings = expander.expand_to_tokens()
        parser_input = expanded_tokens
        if options.expanded_output is not None:
            options.expanded_output.write_text(expander.tokens_to_raw_text(expanded_tokens), encoding="utf-8")
    parser = PovParser(parser_input, source_name, clock=options.clock, options=options)
    scene = parser.parse()
    warnings = list(dict.fromkeys(preprocess_warnings + parser.warnings))
    vrml = VrmlWriter(scene, warnings, options).write(Path(source_name).name)
    return vrml, warnings


def convert_file(input_path: Path, output_path: Path, options: Optional[ConvertOptions] = None) -> list[str]:
    text = input_path.read_text(encoding="utf-8", errors="replace")
    vrml, warnings = convert_pov_to_vrml(text, str(input_path), options)
    output_path.write_text(vrml, encoding="utf-8")
    return warnings


def suite_pov_files(root: Path) -> list[Path]:
    return sorted(path for path in root.glob("*.pov") if path.is_file())


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_compare_suite(root: Path, options: ConvertOptions) -> int:
    import filecmp
    import tempfile
    from time import perf_counter

    pov_files = suite_pov_files(root)
    if not pov_files:
        print(f"No .pov files found in {root}", file=sys.stderr)
        return 1
    print("WRL_COMPARE_SUITE")
    all_match = True
    with tempfile.TemporaryDirectory(prefix="pov2vrml_compare_") as tmp:
        tmpdir = Path(tmp)
        for input_path in pov_files:
            baseline = input_path.with_suffix(".wrl")
            fresh = tmpdir / baseline.name
            started = perf_counter()
            warnings = convert_file(input_path, fresh, options)
            elapsed = perf_counter() - started
            match = baseline.exists() and filecmp.cmp(baseline, fresh, shallow=False)
            all_match = all_match and match
            baseline_size = baseline.stat().st_size if baseline.exists() else "missing"
            baseline_hash = sha256_file(baseline) if baseline.exists() else "missing"
            print(
                f"{baseline.name}: match={match} baseline_size={baseline_size} "
                f"fresh_size={fresh.stat().st_size} warnings={len(warnings)} convert_s={elapsed:.3f}"
            )
            print(f"  baseline_sha256={baseline_hash}")
            print(f"  fresh_sha256   ={sha256_file(fresh)}")
            for warning in warnings:
                print(f"  warning: {warning}")
    print(f"ALL_MATCH={all_match}")
    return 0 if all_match else 1


def timed_conversion_phases(input_path: Path, options: ConvertOptions) -> dict[str, Any]:
    from time import perf_counter

    text = input_path.read_text(encoding="utf-8", errors="replace")
    t0 = perf_counter()
    preprocess_warnings: list[str] = []
    expanded_tokens: list[Token] | None = None
    if options.expand_macros:
        expander = PovMacroExpander(text, str(input_path), options)
        t1 = perf_counter()
        expanded_tokens, preprocess_warnings = expander.expand_to_tokens()
        parser_input: str | list[Token] = expanded_tokens
        t2 = perf_counter()
    else:
        parser_input = text
        t1 = t0
        t2 = t1
    parser = PovParser(parser_input, str(input_path), clock=options.clock, options=options)
    t3 = perf_counter()
    scene = parser.parse()
    t4 = perf_counter()
    warnings = list(dict.fromkeys(preprocess_warnings + parser.warnings))
    writer = VrmlWriter(scene, warnings, options)
    vrml = writer.write(input_path.name)
    t5 = perf_counter()
    return {
        "file": input_path.name,
        "input_bytes": len(text),
        "tokenize_s": t1 - t0,
        "expand_s": t2 - t1,
        "parser_init_s": t3 - t2,
        "parse_s": t4 - t3,
        "write_s": t5 - t4,
        "total_s": t5 - t0,
        "expanded_tokens": len(expanded_tokens) if expanded_tokens is not None else 0,
        "nodes": len(scene.nodes),
        "lights": len(scene.lights),
        "textures": len(writer.texture_defs),
        "output_bytes": len(vrml),
        "warnings": len(warnings),
    }


def run_profile_suite(root: Path, options: ConvertOptions) -> int:
    import cProfile
    import pstats

    pov_files = suite_pov_files(root)
    if not pov_files:
        print(f"No .pov files found in {root}", file=sys.stderr)
        return 1
    print("PROFILE_STAGE_TIMINGS")
    columns = [
        "file",
        "input_bytes",
        "tokenize_s",
        "expand_s",
        "parser_init_s",
        "parse_s",
        "write_s",
        "total_s",
        "expanded_tokens",
        "nodes",
        "lights",
        "textures",
        "output_bytes",
        "warnings",
    ]
    print(",".join(columns))
    for input_path in pov_files:
        row = timed_conversion_phases(input_path, options)
        print(
            ",".join(
                f"{row[column]:.3f}" if column.endswith("_s") else str(row[column])
                for column in columns
            ),
            flush=True,
        )

    focused_functions = {
        "convert_pov_to_vrml",
        "write",
        "texture_lines",
        "bake_procedural_texture",
        "procedural_value",
        "normal_pattern_value",
        "turbulent_point",
        "fbm",
        "value_noise",
        "hash_unit",
        "cellular_value",
        "apply_texture_transform",
        "color_stop_components_at_sorted",
        "expand_to_tokens",
        "expand_tokens",
        "expand_macro_call",
        "expand_while",
        "expand_for",
        "process_declaration",
        "evaluate_declaration_value",
        "evaluate_expression",
        "expression_from_tokens",
        "call_function",
        "token_to_tokens",
        "ident_may_resolve",
        "value_as_scalar",
        "value_as_vector",
        "lookup_name",
    }
    print("PROFILE_FOCUSED_HOTSPOTS")
    for input_path in pov_files:
        text = input_path.read_text(encoding="utf-8", errors="replace")
        profiler = cProfile.Profile()
        vrml, warnings = profiler.runcall(convert_pov_to_vrml, text, str(input_path), options)
        stats = pstats.Stats(profiler).strip_dirs().sort_stats("cumulative")
        print(f"=== {input_path.name} ===")
        print(
            f"output_bytes={len(vrml)} warnings={len(warnings)} "
            f"total_calls={stats.total_calls} prim_calls={stats.prim_calls} total_tt={stats.total_tt:.3f}"
        )
        print("cum_s,self_s,ncalls,primitive_calls,line,function")
        rows = []
        for (filename, line, function), values in stats.stats.items():
            primitive_calls, total_calls, self_time, cumulative_time, _callers = values
            if filename == Path(__file__).name and function in focused_functions:
                rows.append((cumulative_time, self_time, total_calls, primitive_calls, line, function))
        for cumulative_time, self_time, total_calls, primitive_calls, line, function in sorted(rows, reverse=True)[:28]:
            print(f"{cumulative_time:.3f},{self_time:.3f},{total_calls},{primitive_calls},{line},{function}")
    return 0


SAMPLE_POV = """// Minimal sample for pov2vrml_tk.py
camera {
  location <4, 3, -7>
  look_at <0, 0.7, 0>
  angle 38
}

background { color rgb <0.07, 0.09, 0.12> }
light_source { <3, 5, -4>, color rgb <1, 0.95, 0.85> }

#declare WarmRed = texture {
  pigment { color rgb <0.9, 0.18, 0.12> }
  finish { ambient 0.2 phong 0.4 roughness 0.08 }
}

union {
  sphere { <0, 1.1, 0>, 0.85 texture { WarmRed } }
  box { <-1.25, -0.1, -1.25>, <1.25, 0.08, 1.25>
    texture { pigment { color rgb <0.22, 0.55, 0.72> } }
  }
  cylinder { <-1.2, 0, 0>, <-1.2, 1.8, 0>, 0.08
    texture { pigment { color rgb <0.95, 0.8, 0.25> } }
  }
  cone { <1.15, 0, 0>, 0.35, <1.15, 1.4, 0>, 0.02
    texture { pigment { color rgb <0.25, 0.8, 0.48> } }
  }
  torus { 0.65, 0.08 translate <0, 0.22, 0> rotate <90, 0, 0>
    texture { pigment { color rgb <0.7, 0.45, 0.9> } }
  }
}
"""


def parse_filetype_patterns(filetypes: list[tuple[str, str]]) -> list[str]:
    patterns: list[str] = []
    for _, raw_patterns in filetypes:
        patterns.extend(part for part in raw_patterns.split() if part and part != "*.*")
    return patterns or ["*"]


def path_matches_patterns(path: Path, patterns: list[str]) -> bool:
    if "*" in patterns:
        return True
    return any(path.match(pattern) for pattern in patterns)


class DarkFileDialog:
    def __init__(
        self,
        parent: Any,
        title: str,
        mode: str,
        initialdir: str,
        initialfile: str = "",
        defaultextension: str = "",
        filetypes: Optional[list[tuple[str, str]]] = None,
    ) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.ttk = ttk
        self.parent = parent
        self.mode = mode
        self.defaultextension = defaultextension
        self.patterns = parse_filetype_patterns(filetypes or [("All files", "*.*")])
        self.current_dir = Path(initialdir or os.getcwd()).expanduser()
        if not self.current_dir.exists() or not self.current_dir.is_dir():
            self.current_dir = Path(os.getcwd())
        self.result: Optional[str] = None
        self.window = tk.Toplevel(parent)
        self.window.title(title)
        self.window.configure(bg=DARK_BG)
        self.window.geometry("760x500")
        self.window.minsize(580, 360)
        self.window.transient(parent)
        self.window.grab_set()
        self.window.columnconfigure(0, weight=1)
        self.window.rowconfigure(1, weight=1)
        self.path_var = tk.StringVar(value=str(self.current_dir))
        self.name_var = tk.StringVar(value=initialfile)
        self.status_var = tk.StringVar(value="")
        self.entries: list[Path] = []
        self.build()
        self.refresh()
        self.window.bind("<Escape>", lambda _event: self.cancel())
        self.window.bind("<Return>", lambda _event: self.accept())
        self.window.protocol("WM_DELETE_WINDOW", self.cancel)
        self.window.wait_visibility()
        self.window.focus_force()

    def build(self) -> None:
        tk = self.tk
        ttk = self.ttk

        top = ttk.Frame(self.window, padding=10)
        top.grid(row=0, column=0, sticky="ew")
        top.columnconfigure(1, weight=1)
        ttk.Button(top, text="Up", command=self.go_up).grid(row=0, column=0, padx=(0, 8))
        folder_entry = ttk.Entry(top, textvariable=self.path_var)
        folder_entry.grid(row=0, column=1, sticky="ew")
        ttk.Button(top, text="Go", command=self.go_to_path).grid(row=0, column=2, padx=(8, 0))

        middle = ttk.Frame(self.window, padding=(10, 0, 10, 8))
        middle.grid(row=1, column=0, sticky="nsew")
        middle.columnconfigure(0, weight=1)
        middle.rowconfigure(0, weight=1)
        self.listbox = tk.Listbox(
            middle,
            activestyle="none",
            bg=DARK_FIELD,
            fg=DARK_TEXT,
            selectbackground=DARK_SELECT,
            selectforeground="#eeeeee",
            highlightbackground=DARK_BORDER,
            highlightcolor=DARK_BORDER,
            relief="solid",
            borderwidth=1,
            font=("Consolas", 10),
        )
        self.listbox.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(middle, command=self.listbox.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.listbox.configure(yscrollcommand=scrollbar.set)
        self.listbox.bind("<<ListboxSelect>>", self.on_select)
        self.listbox.bind("<Double-Button-1>", self.on_double_click)

        bottom = ttk.Frame(self.window, padding=(10, 0, 10, 10))
        bottom.grid(row=2, column=0, sticky="ew")
        bottom.columnconfigure(1, weight=1)
        ttk.Label(bottom, text="File").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.name_entry = ttk.Entry(bottom, textvariable=self.name_var)
        self.name_entry.grid(row=0, column=1, sticky="ew")
        action_text = "Open" if self.mode == "open" else "Save"
        ttk.Button(bottom, text=action_text, command=self.accept).grid(row=0, column=2, padx=(8, 0))
        ttk.Button(bottom, text="Cancel", command=self.cancel).grid(row=0, column=3, padx=(8, 0))
        ttk.Label(bottom, textvariable=self.status_var, foreground=DARK_MUTED).grid(
            row=1, column=0, columnspan=4, sticky="w", pady=(8, 0)
        )

    def refresh(self) -> None:
        self.entries = []
        self.listbox.delete(0, "end")
        self.path_var.set(str(self.current_dir))
        try:
            children = sorted(self.current_dir.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError as exc:
            self.status_var.set(str(exc))
            return
        for child in children:
            if child.name.startswith("."):
                continue
            if child.is_dir() or path_matches_patterns(child, self.patterns):
                self.entries.append(child)
                label = f"[{child.name}]" if child.is_dir() else child.name
                self.listbox.insert("end", label)
        self.status_var.set(f"{len(self.entries)} visible item(s)")

    def selection(self) -> Optional[Path]:
        selected = self.listbox.curselection()
        if not selected:
            return None
        index = int(selected[0])
        if 0 <= index < len(self.entries):
            return self.entries[index]
        return None

    def on_select(self, _event: Any = None) -> None:
        path = self.selection()
        if path and path.is_file():
            self.name_var.set(path.name)

    def on_double_click(self, _event: Any = None) -> None:
        path = self.selection()
        if path is None:
            return
        if path.is_dir():
            self.current_dir = path
            self.refresh()
        elif self.mode == "open":
            self.result = str(path)
            self.window.destroy()
        else:
            self.name_var.set(path.name)

    def go_up(self) -> None:
        parent = self.current_dir.parent
        if parent != self.current_dir:
            self.current_dir = parent
            self.refresh()

    def go_to_path(self) -> None:
        path = Path(self.path_var.get()).expanduser()
        if path.exists() and path.is_dir():
            self.current_dir = path
            self.refresh()
        else:
            self.status_var.set("Folder does not exist")

    def accept(self) -> None:
        name = self.name_var.get().strip()
        selected = self.selection()
        if self.mode == "open" and not name and selected and selected.is_file():
            name = selected.name
        if not name:
            self.status_var.set("Choose or type a file name")
            return
        path = Path(name).expanduser()
        if not path.is_absolute():
            path = self.current_dir / path
        if self.mode == "open" and (not path.exists() or not path.is_file()):
            self.status_var.set("File does not exist")
            return
        if self.mode == "save" and self.defaultextension and not path.suffix:
            path = path.with_suffix(self.defaultextension)
        self.result = str(path)
        self.window.destroy()

    def cancel(self) -> None:
        self.result = None
        self.window.destroy()

    def show(self) -> Optional[str]:
        self.parent.wait_window(self.window)
        return self.result


class ConverterGui:
    def __init__(self) -> None:
        import tkinter as tk
        from tkinter import messagebox, ttk

        self.tk = tk
        self.messagebox = messagebox
        self.ttk = ttk
        self.root = tk.Tk()
        self.root.title(APP_NAME)
        self.root.geometry("920x680")
        self.root.configure(bg=DARK_BG)
        self.style = ttk.Style(self.root)
        self.configure_dark_theme()
        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.plane_size_var = tk.StringVar(value="100")
        self.cone_segments_var = tk.StringVar(value="32")
        self.torus_major_var = tk.StringVar(value="40")
        self.torus_minor_var = tk.StringVar(value="14")
        self.texture_size_var = tk.StringVar(value="48")
        self.material_mode_var = tk.StringVar(value="color-match")
        self.include_comments_var = tk.BooleanVar(value=True)
        self.proc_textures_var = tk.BooleanVar(value=True)
        self.auto_scene_lighting_var = tk.BooleanVar(value=True)
        self.global_sun_var = tk.BooleanVar(value=False)
        self.camera_light_var = tk.BooleanVar(value=False)
        self.global_sun_intensity_var = tk.StringVar(value="0.85")
        self.camera_light_intensity_var = tk.StringVar(value="0.9")
        self.status_var = tk.StringVar(value="Choose a .pov file and convert it to VRML97 (.wrl).")
        self.build()

    def configure_dark_theme(self) -> None:
        try:
            self.style.theme_use("clam")
        except self.tk.TclError:
            pass
        self.root.option_add("*Background", DARK_BG)
        self.root.option_add("*Foreground", DARK_TEXT)
        self.root.option_add("*Entry.Background", DARK_FIELD)
        self.root.option_add("*Entry.Foreground", DARK_TEXT)
        self.root.option_add("*Text.Background", DARK_FIELD)
        self.root.option_add("*Text.Foreground", DARK_TEXT)
        self.root.option_add("*Listbox.Background", DARK_FIELD)
        self.root.option_add("*Listbox.Foreground", DARK_TEXT)
        self.style.configure(".", background=DARK_BG, foreground=DARK_TEXT, fieldbackground=DARK_FIELD)
        self.style.configure("TFrame", background=DARK_BG)
        self.style.configure("TLabelframe", background=DARK_BG, bordercolor=DARK_BORDER, relief="solid")
        self.style.configure("TLabelframe.Label", background=DARK_BG, foreground=DARK_TEXT)
        self.style.configure("TLabel", background=DARK_BG, foreground=DARK_TEXT)
        self.style.configure("TCheckbutton", background=DARK_BG, foreground=DARK_TEXT)
        self.style.map(
            "TCheckbutton",
            background=[("active", DARK_BG), ("selected", DARK_BG)],
            foreground=[("disabled", DARK_MUTED), ("active", "#d0d0d0")],
        )
        self.style.configure(
            "TEntry",
            fieldbackground=DARK_FIELD,
            foreground=DARK_TEXT,
            insertcolor=DARK_TEXT,
            bordercolor=DARK_BORDER,
            lightcolor=DARK_BORDER,
            darkcolor=DARK_BORDER,
        )
        self.style.map(
            "TEntry",
            fieldbackground=[("readonly", DARK_FIELD), ("focus", DARK_FIELD)],
            foreground=[("readonly", DARK_TEXT), ("focus", DARK_TEXT)],
        )
        self.style.configure(
            "TButton",
            background=DARK_BUTTON,
            foreground=DARK_TEXT,
            bordercolor=DARK_BORDER,
            focusthickness=1,
            focuscolor=DARK_SELECT,
            padding=(10, 4),
        )
        self.style.map(
            "TButton",
            background=[("pressed", DARK_SELECT), ("active", "#222222")],
            foreground=[("disabled", DARK_MUTED), ("active", "#eeeeee")],
        )
        self.style.configure(
            "Vertical.TScrollbar",
            background=DARK_BUTTON,
            troughcolor=DARK_FIELD,
            bordercolor=DARK_BORDER,
            arrowcolor=DARK_TEXT,
        )

    def build(self) -> None:
        tk = self.tk
        ttk = self.ttk
        root = self.root
        root.columnconfigure(0, weight=1)
        root.rowconfigure(3, weight=1)

        file_frame = ttk.LabelFrame(root, text="Files", padding=12)
        file_frame.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 6))
        file_frame.columnconfigure(1, weight=1)

        ttk.Label(file_frame, text="POV input").grid(row=0, column=0, sticky="w")
        ttk.Entry(file_frame, textvariable=self.input_var).grid(row=0, column=1, sticky="ew", padx=8, pady=3)
        ttk.Button(file_frame, text="Browse", command=self.browse_input).grid(row=0, column=2, pady=3)

        ttk.Label(file_frame, text="WRL output").grid(row=1, column=0, sticky="w")
        ttk.Entry(file_frame, textvariable=self.output_var).grid(row=1, column=1, sticky="ew", padx=8, pady=3)
        ttk.Button(file_frame, text="Browse", command=self.browse_output).grid(row=1, column=2, pady=3)

        options = ttk.LabelFrame(root, text="Conversion Options", padding=12)
        options.grid(row=1, column=0, sticky="ew", padx=12, pady=6)
        for col in range(8):
            options.columnconfigure(col, weight=1 if col in {1, 3, 5, 7} else 0)

        ttk.Label(options, text="Plane size").grid(row=0, column=0, sticky="w")
        ttk.Entry(options, width=9, textvariable=self.plane_size_var).grid(row=0, column=1, sticky="w", padx=(6, 14))
        ttk.Label(options, text="Cone segments").grid(row=0, column=2, sticky="w")
        ttk.Entry(options, width=9, textvariable=self.cone_segments_var).grid(row=0, column=3, sticky="w", padx=(6, 14))
        ttk.Label(options, text="Torus major/minor").grid(row=0, column=4, sticky="w")
        ttk.Entry(options, width=7, textvariable=self.torus_major_var).grid(row=0, column=5, sticky="w", padx=(6, 4))
        ttk.Entry(options, width=7, textvariable=self.torus_minor_var).grid(row=0, column=6, sticky="w", padx=(0, 14))
        ttk.Checkbutton(options, text="Comments", variable=self.include_comments_var).grid(row=0, column=7, sticky="e")
        ttk.Checkbutton(options, text="Procedural textures", variable=self.proc_textures_var).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(8, 0)
        )
        ttk.Label(options, text="Texture size").grid(row=1, column=2, sticky="w", pady=(8, 0))
        ttk.Entry(options, width=9, textvariable=self.texture_size_var).grid(
            row=1, column=3, sticky="w", padx=(6, 14), pady=(8, 0)
        )
        ttk.Checkbutton(options, text="Scene lighting fill", variable=self.auto_scene_lighting_var).grid(
            row=1, column=4, columnspan=2, sticky="w", pady=(8, 0)
        )
        ttk.Checkbutton(options, text="Global sun", variable=self.global_sun_var).grid(
            row=1, column=6, sticky="w", pady=(8, 0)
        )
        ttk.Checkbutton(options, text="Camera light", variable=self.camera_light_var).grid(
            row=1, column=7, sticky="e", pady=(8, 0)
        )
        ttk.Label(options, text="Sun intensity").grid(row=2, column=0, sticky="w", pady=(8, 0))
        ttk.Entry(options, width=9, textvariable=self.global_sun_intensity_var).grid(
            row=2, column=1, sticky="w", padx=(6, 14), pady=(8, 0)
        )
        ttk.Label(options, text="Camera intensity").grid(row=2, column=2, sticky="w", pady=(8, 0))
        ttk.Entry(options, width=9, textvariable=self.camera_light_intensity_var).grid(
            row=2, column=3, sticky="w", padx=(6, 14), pady=(8, 0)
        )
        ttk.Label(options, text="Material mode").grid(row=2, column=4, sticky="w", pady=(8, 0))
        ttk.Combobox(
            options,
            width=13,
            textvariable=self.material_mode_var,
            values=("color-match", "display"),
            state="readonly",
        ).grid(row=2, column=5, columnspan=2, sticky="w", padx=(6, 14), pady=(8, 0))

        actions = ttk.Frame(root, padding=(12, 6))
        actions.grid(row=2, column=0, sticky="ew")
        actions.columnconfigure(3, weight=1)
        ttk.Button(actions, text="Convert", command=self.convert).grid(row=0, column=0, padx=(0, 8))
        ttk.Button(actions, text="Write Sample POV", command=self.write_sample).grid(row=0, column=1, padx=(0, 8))
        ttk.Button(actions, text="Clear Log", command=self.clear_log).grid(row=0, column=2, padx=(0, 8))
        ttk.Label(actions, textvariable=self.status_var).grid(row=0, column=3, sticky="e")

        log_frame = ttk.LabelFrame(root, text="Log", padding=8)
        log_frame.grid(row=3, column=0, sticky="nsew", padx=12, pady=(6, 12))
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        self.log = tk.Text(
            log_frame,
            wrap="word",
            height=18,
            font=("Consolas", 10),
            bg=DARK_FIELD,
            fg=DARK_TEXT,
            insertbackground=DARK_TEXT,
            selectbackground=DARK_SELECT,
            selectforeground="#eeeeee",
            highlightbackground=DARK_BORDER,
            highlightcolor=DARK_BORDER,
            relief="solid",
            borderwidth=1,
        )
        self.log.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(log_frame, command=self.log.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.log.configure(yscrollcommand=scrollbar.set)
        self.append_log(
            "Supported geometry: sphere, box, cylinder, cone/frustum, torus, triangle, prism, mesh, mesh2, plane, "
            "union/merge/object declarations, camera, light_source, background, baked procedural textures.\n"
        )

    def options(self) -> ConvertOptions:
        return ConvertOptions(
            plane_size=max(1.0, float(self.plane_size_var.get() or "100")),
            cone_segments=max(8, int(float(self.cone_segments_var.get() or "32"))),
            torus_major_segments=max(8, int(float(self.torus_major_var.get() or "40"))),
            torus_minor_segments=max(6, int(float(self.torus_minor_var.get() or "14"))),
            include_comments=bool(self.include_comments_var.get()),
            bake_procedural_textures=bool(self.proc_textures_var.get()),
            procedural_texture_size=max(2, min(512, int(float(self.texture_size_var.get() or "48")))),
            material_mode=self.material_mode_var.get()
            if self.material_mode_var.get() in {"display", "color-match"}
            else "display",
            auto_scene_lighting=bool(self.auto_scene_lighting_var.get()),
            add_global_sun=bool(self.global_sun_var.get()),
            add_camera_light=bool(self.camera_light_var.get()),
            global_sun_intensity=clamp(float(self.global_sun_intensity_var.get() or "0.85")),
            camera_light_intensity=clamp(float(self.camera_light_intensity_var.get() or "0.9")),
        )

    def browse_input(self) -> None:
        filename = DarkFileDialog(
            self.root,
            title="Choose POV-Ray file",
            mode="open",
            initialdir=str(Path(self.input_var.get()).expanduser().parent)
            if self.input_var.get()
            else os.getcwd(),
            filetypes=[("POV-Ray files", "*.pov *.inc"), ("All files", "*.*")],
        ).show()
        if filename:
            self.input_var.set(filename)
            if not self.output_var.get():
                self.output_var.set(str(Path(filename).with_suffix(".wrl")))

    def browse_output(self) -> None:
        initial = self.output_var.get() or (
            str(Path(self.input_var.get()).with_suffix(".wrl")) if self.input_var.get() else ""
        )
        filename = DarkFileDialog(
            self.root,
            title="Save WRL file",
            mode="save",
            initialfile=Path(initial).name if initial else "scene.wrl",
            initialdir=str(Path(initial).parent) if initial else os.getcwd(),
            defaultextension=".wrl",
            filetypes=[("VRML files", "*.wrl"), ("All files", "*.*")],
        ).show()
        if filename:
            self.output_var.set(filename)

    def convert(self) -> None:
        try:
            input_text = self.input_var.get().strip()
            output_text = self.output_var.get().strip()
            if not input_text:
                self.messagebox.showwarning("Missing input", "Choose a POV input file first.")
                return
            input_path = Path(input_text).expanduser()
            output_path = Path(output_text).expanduser() if output_text else input_path.with_suffix(".wrl")
            if not input_path.exists():
                self.messagebox.showerror("Input not found", f"Input file does not exist:\n{input_path}")
                return
            if not output_text:
                self.output_var.set(str(output_path))
            warnings = convert_file(input_path, output_path, self.options())
            self.append_log(f"\nConverted:\n  {input_path}\n  -> {output_path}\n")
            if warnings:
                self.append_log(f"\nWarnings ({len(warnings)}):\n" + "\n".join(f"- {w}" for w in warnings) + "\n")
            else:
                self.append_log("\nNo warnings.\n")
            self.status_var.set(f"Wrote {output_path.name}")
        except Exception as exc:  # GUI should show unexpected failures cleanly.
            self.append_log("\nConversion failed:\n" + traceback.format_exc() + "\n")
            self.messagebox.showerror("Conversion failed", str(exc))

    def write_sample(self) -> None:
        filename = DarkFileDialog(
            self.root,
            title="Write sample POV file",
            mode="save",
            initialdir=os.getcwd(),
            initialfile="sample_scene.pov",
            defaultextension=".pov",
            filetypes=[("POV-Ray files", "*.pov"), ("All files", "*.*")],
        ).show()
        if filename:
            path = Path(filename)
            path.write_text(SAMPLE_POV, encoding="utf-8")
            self.input_var.set(str(path))
            self.output_var.set(str(path.with_suffix(".wrl")))
            self.append_log(f"\nWrote sample POV scene:\n  {path}\n")

    def clear_log(self) -> None:
        self.log.delete("1.0", "end")

    def append_log(self, text: str) -> None:
        self.log.insert("end", text)
        self.log.see("end")

    def run(self) -> None:
        self.root.mainloop()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"{APP_NAME}: convert a small, practical subset of POV-Ray scenes to WRL/VRML97.",
        epilog="Headless use: python3 pov2vrml_tk.py input.pov output.wrl. "
        "The GUI starts only when no input file is supplied.",
    )
    parser.add_argument("input", nargs="?", type=Path, help="Input .pov/.inc file")
    parser.add_argument("output", nargs="?", type=Path, help="Output .wrl file")
    parser.add_argument("--batch", action="store_true", help="Run without launching the Tkinter GUI")
    parser.add_argument("--sample", type=Path, help="Write a sample POV file to this path and exit")
    parser.add_argument("--plane-size", type=float, default=100.0, help="Finite size used for POV infinite planes")
    parser.add_argument("--cone-segments", type=int, default=32, help="Segments for cone/frustum meshes")
    parser.add_argument("--torus-major", type=int, default=40, help="Major ring segments for torus meshes")
    parser.add_argument("--torus-minor", type=int, default=14, help="Minor tube segments for torus meshes")
    parser.add_argument("--csg-cutout-steps", type=int, default=8, help="Sampling steps for rounded CSG box cutouts")
    parser.add_argument(
        "--max-csg-cutout-cells",
        type=int,
        default=250_000,
        help="Maximum cells for one CSG box cutout mesh before reducing sampling",
    )
    parser.add_argument("--no-comments", action="store_true", help="Do not include explanatory comments in VRML")
    parser.add_argument("--clock", type=float, default=0.0, help="POV clock value used when freezing animated expressions")
    parser.add_argument("--no-macro-expansion", action="store_true", help="Disable finite #macro/#for/#while expansion")
    parser.add_argument("--expanded-output", type=Path, help="Write the macro-expanded intermediate POV text")
    parser.add_argument("--no-procedural-textures", action="store_true", help="Use flat fallback colors instead of baked procedural textures")
    parser.add_argument("--texture-size", type=int, default=48, help="Baked procedural texture size in pixels")
    parser.add_argument(
        "--material-mode",
        choices=("display", "color-match"),
        default="color-match",
        help=(
            "Material approximation mode: color-match preserves pigment colors; "
            "display keeps legacy viewer-oriented lifts"
        ),
    )
    parser.add_argument("--no-scene-lighting", action="store_true", help="Disable ambient/radiosity display fill approximation")
    parser.add_argument("--radiosity-fill-strength", type=float, default=0.48, help="Emissive fill scale used for POV radiosity brightness")
    parser.add_argument("--ambient-fill-floor", type=float, default=0.08, help="Minimum emissive fill when POV ambient/radiosity is present")
    parser.add_argument("--add-sun", action="store_true", help="Add an optional global sun DirectionalLight to the VRML scene")
    parser.add_argument("--sun-intensity", type=float, default=0.85, help="Intensity for --add-sun, clamped to 0..1")
    parser.add_argument("--add-camera-light", action="store_true", help="Add an optional SpotLight emitted from the initial camera view")
    parser.add_argument("--camera-light-intensity", type=float, default=0.9, help="Intensity for --add-camera-light, clamped to 0..1")
    parser.add_argument("--no-camera-distance-adjust", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--camera-distance-reference-angle", type=float, default=45.0, help=argparse.SUPPRESS)
    parser.add_argument("--camera-distance-adjust-strength", type=float, default=0.0, help=argparse.SUPPRESS)
    parser.add_argument("--compare-suite", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--profile-suite", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.sample:
        args.sample.write_text(SAMPLE_POV, encoding="utf-8")
        print(f"Wrote sample POV scene: {args.sample}")
        return 0
    options = ConvertOptions(
        plane_size=args.plane_size,
        cone_segments=args.cone_segments,
        torus_major_segments=args.torus_major,
        torus_minor_segments=args.torus_minor,
        csg_cutout_circle_steps=max(2, args.csg_cutout_steps),
        max_csg_cutout_cells=max(1, args.max_csg_cutout_cells),
        include_comments=not args.no_comments,
        expand_macros=not args.no_macro_expansion,
        clock=args.clock,
        expanded_output=args.expanded_output,
        bake_procedural_textures=not args.no_procedural_textures,
        procedural_texture_size=max(2, min(512, args.texture_size)),
        material_mode=args.material_mode,
        auto_scene_lighting=not args.no_scene_lighting,
        radiosity_fill_strength=max(0.0, args.radiosity_fill_strength),
        ambient_fill_floor=max(0.0, args.ambient_fill_floor),
        add_global_sun=bool(args.add_sun),
        add_camera_light=bool(args.add_camera_light),
        global_sun_intensity=clamp(args.sun_intensity),
        camera_light_intensity=clamp(args.camera_light_intensity),
    )
    if args.compare_suite:
        return run_compare_suite(Path.cwd(), options)
    if args.profile_suite:
        return run_profile_suite(Path.cwd(), options)
    if args.batch or args.input:
        if not args.input:
            print("error: batch mode needs an input file", file=sys.stderr)
            return 2
        output = args.output or args.input.with_suffix(".wrl")
        warnings = convert_file(args.input, output, options)
        print(f"Wrote {output}")
        if warnings:
            print(f"Warnings ({len(warnings)}):")
            for warning in warnings:
                print(f"- {warning}")
        return 0
    ConverterGui().run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
