//! 64-bit CAD orbit/turntable camera, navigation presets, ViewCube snaps, and RTE matrices.

use serde::{Deserialize, Serialize};

use crate::error::ViewError;

/// Projection mode used by [`OrbitCamera`].
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum ProjectionMode {
    /// Perspective projection with vertical field of view.
    #[default]
    Perspective,
    /// True-scale orthographic projection with zero foreshortening.
    Orthographic,
}

/// Mouse button or simultaneous button chord used for viewport camera navigation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum NavMouseButton {
    /// Primary (left) mouse button.
    Left,
    /// Middle mouse button / scroll-wheel click.
    Middle,
    /// Secondary (right) mouse button.
    Right,
    /// Simultaneous middle + right mouse button chord.
    MiddleRightChord,
}

/// Keyboard modifier state active during a viewport mouse drag.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct NavModifiers {
    /// Shift modifier held.
    pub shift: bool,
    /// Control modifier held.
    pub ctrl: bool,
    /// Alt / Option modifier held.
    pub alt: bool,
    /// Super / Command / Meta modifier held.
    pub meta: bool,
}

impl NavModifiers {
    /// No modifier keys held.
    #[inline]
    pub const fn none() -> Self {
        Self {
            shift: false,
            ctrl: false,
            alt: false,
            meta: false,
        }
    }

    /// Shift modifier only.
    #[inline]
    pub const fn shift() -> Self {
        Self {
            shift: true,
            ctrl: false,
            alt: false,
            meta: false,
        }
    }

    /// Control modifier only.
    #[inline]
    pub const fn ctrl() -> Self {
        Self {
            shift: false,
            ctrl: true,
            alt: false,
            meta: false,
        }
    }

    /// Alt / Option modifier only.
    #[inline]
    pub const fn alt() -> Self {
        Self {
            shift: false,
            ctrl: false,
            alt: true,
            meta: false,
        }
    }

    /// Shift + Control modifiers held together.
    #[inline]
    pub const fn shift_ctrl() -> Self {
        Self {
            shift: true,
            ctrl: true,
            alt: false,
            meta: false,
        }
    }
}

/// Camera action triggered by a viewport navigation gesture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum NavAction {
    /// Orbit/tumble camera around pivot target.
    Orbit,
    /// Pan camera laterally in the image plane.
    Pan,
    /// Dolly/zoom camera along the view ray.
    Zoom,
}

/// Mouse button + keyboard modifier combination bound to a [`NavAction`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NavChord {
    /// Required mouse button or button chord.
    pub button: NavMouseButton,
    /// Required keyboard modifiers.
    pub modifiers: NavModifiers,
}

impl NavChord {
    /// Creates a new [`NavChord`] from `button` and `modifiers`.
    #[inline]
    pub const fn new(button: NavMouseButton, modifiers: NavModifiers) -> Self {
        Self { button, modifiers }
    }

    /// Returns `true` when `button` and `modifiers` match this chord exactly.
    #[inline]
    pub const fn matches(self, button: NavMouseButton, modifiers: NavModifiers) -> bool {
        (self.button as u8) == (button as u8)
            && self.modifiers.shift == modifiers.shift
            && self.modifiers.ctrl == modifiers.ctrl
            && self.modifiers.alt == modifiers.alt
            && self.modifiers.meta == modifiers.meta
    }
}

/// Complete drag and scroll input binding table for a [`NavPreset`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NavBindings {
    /// Chord that orbits the camera.
    pub orbit: NavChord,
    /// Primary chord that pans the camera.
    pub pan: NavChord,
    /// Optional secondary chord that also pans the camera (for example bare RMB drag).
    #[serde(default)]
    pub pan_alt: Option<NavChord>,
    /// Optional drag chord that zooms the camera.
    pub zoom_drag: Option<NavChord>,
    /// Enables scroll-wheel cursor zoom when `true`.
    pub wheel_zoom: bool,
    /// Enables two-finger trackpad pan gestures when `true`.
    pub two_finger_pan: bool,
}

/// Mouse and trackpad viewport navigation binding preset.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum NavPreset {
    /// Default viewport bindings (right-drag orbit, middle-drag or shift+middle pan, wheel cursor zoom).
    #[default]
    Calibr,
    /// Classic mechanical CAD middle-drag orbit with ctrl+middle zoom and shift+middle pan.
    ClassicCad,
    /// Laptop trackpad two-finger pan/zoom with shift+left orbit.
    Trackpad,
    /// Right-mouse-button drag to orbit, middle-drag to pan.
    RightDrag,
    /// Middle-mouse-button orbit with alt+middle pan.
    MiddleOrbit,
    /// Shift+middle-mouse pan with right-drag orbit.
    ShiftMiddlePan,
    /// Shift+middle-mouse orbit with middle-drag pan and ctrl+middle zoom.
    ShiftMiddleOrbit,
    /// Alt+left-drag orbit with alt+middle pan and alt+right zoom.
    AltLeftOrbit,
    /// Middle-drag pan with middle+right chord orbit and ctrl+middle zoom.
    MiddleRightChordOrbit,
}

impl NavPreset {
    /// Returns every supported [`NavPreset`] variant in deterministic UI order.
    #[inline]
    pub const fn all() -> &'static [Self] {
        &[
            Self::Calibr,
            Self::ClassicCad,
            Self::Trackpad,
            Self::RightDrag,
            Self::MiddleOrbit,
            Self::ShiftMiddlePan,
            Self::ShiftMiddleOrbit,
            Self::AltLeftOrbit,
            Self::MiddleRightChordOrbit,
        ]
    }

    /// Returns a concise interaction-style display label for status bars and menus.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Calibr => "Calibr Default",
            Self::ClassicCad => "Classic CAD",
            Self::Trackpad => "Trackpad Two-Finger",
            Self::RightDrag => "Right-Drag Orbit",
            Self::MiddleOrbit => "Middle-Button Orbit",
            Self::ShiftMiddlePan => "Shift+Middle Pan",
            Self::ShiftMiddleOrbit => "Shift+Middle Orbit",
            Self::AltLeftOrbit => "Alt+Left Orbit",
            Self::MiddleRightChordOrbit => "Middle+Right Chord Orbit",
        }
    }

    /// Returns the exact mouse-button and keyboard-modifier [`NavBindings`] for this preset.
    #[inline]
    pub const fn bindings(self) -> NavBindings {
        match self {
            Self::Calibr => NavBindings {
                orbit: NavChord::new(NavMouseButton::Right, NavModifiers::none()),
                pan: NavChord::new(NavMouseButton::Middle, NavModifiers::none()),
                pan_alt: Some(NavChord::new(NavMouseButton::Middle, NavModifiers::shift())),
                zoom_drag: Some(NavChord::new(NavMouseButton::Middle, NavModifiers::ctrl())),
                wheel_zoom: true,
                two_finger_pan: false,
            },
            Self::ClassicCad => NavBindings {
                orbit: NavChord::new(NavMouseButton::Middle, NavModifiers::none()),
                pan: NavChord::new(NavMouseButton::Middle, NavModifiers::ctrl()),
                pan_alt: None,
                zoom_drag: Some(NavChord::new(NavMouseButton::Middle, NavModifiers::shift())),
                wheel_zoom: true,
                two_finger_pan: false,
            },
            Self::Trackpad => NavBindings {
                orbit: NavChord::new(NavMouseButton::Left, NavModifiers::shift()),
                pan: NavChord::new(NavMouseButton::Left, NavModifiers::alt()),
                pan_alt: None,
                zoom_drag: Some(NavChord::new(NavMouseButton::Left, NavModifiers::ctrl())),
                wheel_zoom: true,
                two_finger_pan: true,
            },
            Self::RightDrag => NavBindings {
                orbit: NavChord::new(NavMouseButton::Right, NavModifiers::none()),
                pan: NavChord::new(NavMouseButton::Middle, NavModifiers::none()),
                pan_alt: None,
                zoom_drag: Some(NavChord::new(NavMouseButton::Right, NavModifiers::ctrl())),
                wheel_zoom: true,
                two_finger_pan: false,
            },
            Self::MiddleOrbit => NavBindings {
                orbit: NavChord::new(NavMouseButton::Middle, NavModifiers::none()),
                pan: NavChord::new(NavMouseButton::Middle, NavModifiers::alt()),
                pan_alt: None,
                zoom_drag: Some(NavChord::new(NavMouseButton::Middle, NavModifiers::ctrl())),
                wheel_zoom: true,
                two_finger_pan: false,
            },
            Self::ShiftMiddlePan => NavBindings {
                orbit: NavChord::new(NavMouseButton::Right, NavModifiers::none()),
                pan: NavChord::new(NavMouseButton::Middle, NavModifiers::shift()),
                pan_alt: None,
                zoom_drag: Some(NavChord::new(NavMouseButton::Middle, NavModifiers::ctrl())),
                wheel_zoom: true,
                two_finger_pan: false,
            },
            Self::ShiftMiddleOrbit => NavBindings {
                orbit: NavChord::new(NavMouseButton::Middle, NavModifiers::shift()),
                pan: NavChord::new(NavMouseButton::Middle, NavModifiers::none()),
                pan_alt: None,
                zoom_drag: Some(NavChord::new(NavMouseButton::Middle, NavModifiers::ctrl())),
                wheel_zoom: true,
                two_finger_pan: false,
            },
            Self::AltLeftOrbit => NavBindings {
                orbit: NavChord::new(NavMouseButton::Left, NavModifiers::alt()),
                pan: NavChord::new(NavMouseButton::Middle, NavModifiers::alt()),
                pan_alt: None,
                zoom_drag: Some(NavChord::new(NavMouseButton::Right, NavModifiers::alt())),
                wheel_zoom: true,
                two_finger_pan: false,
            },
            Self::MiddleRightChordOrbit => NavBindings {
                orbit: NavChord::new(NavMouseButton::MiddleRightChord, NavModifiers::none()),
                pan: NavChord::new(NavMouseButton::Middle, NavModifiers::none()),
                pan_alt: None,
                zoom_drag: Some(NavChord::new(NavMouseButton::Middle, NavModifiers::ctrl())),
                wheel_zoom: true,
                two_finger_pan: false,
            },
        }
    }

    /// Resolves a pointer drag `(button, modifiers)` into the active [`NavAction`], if bound.
    #[inline]
    pub const fn resolve_drag(
        self,
        button: NavMouseButton,
        modifiers: NavModifiers,
    ) -> Option<NavAction> {
        let b = self.bindings();
        if b.orbit.matches(button, modifiers) {
            Some(NavAction::Orbit)
        } else if b.pan.matches(button, modifiers)
            || match b.pan_alt {
                Some(alt) => alt.matches(button, modifiers),
                None => false,
            }
        {
            Some(NavAction::Pan)
        } else if let Some(zoom) = b.zoom_drag
            && zoom.matches(button, modifiers)
        {
            Some(NavAction::Zoom)
        } else {
            None
        }
    }
}

/// Named orthogonal and axonometric standard views for the ViewCube and view bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StandardView {
    /// Front elevation looking toward `+Y` with `+X` right and `+Z` up.
    Front,
    /// Back elevation looking toward `-Y` with `-X` right and `+Z` up.
    Back,
    /// Left elevation looking toward `+X` with `-Y` right and `+Z` up.
    Left,
    /// Right elevation looking toward `-X` with `+Y` right and `+Z` up.
    Right,
    /// Top plan view looking toward `-Z` with `+X` right and `+Y` up.
    Top,
    /// Bottom plan view looking toward `+Z` with `+X` right and `-Y` up.
    Bottom,
    /// Equal-angle isometric view from the `(+X, -Y, +Z)` octant.
    Isometric,
    /// Unequal-foreshortening trimetric view from the `(+X, -Y, +Z)` octant.
    Trimetric,
}

/// Six-degree-of-freedom input delta from a 3D motion controller.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct SpaceMouseDelta {
    /// Lateral translation delta (right/left).
    pub tx: f64,
    /// Vertical translation delta (up/down).
    pub ty: f64,
    /// Axial zoom/dolly translation delta (forward/backward).
    pub tz: f64,
    /// Pitch angular velocity around camera right axis (rad/s).
    pub rx: f64,
    /// Yaw angular velocity around camera up axis (rad/s).
    pub ry: f64,
    /// Roll angular velocity around camera view axis (rad/s).
    pub rz: f64,
}

#[inline]
const fn default_focal_length_mm() -> f64 {
    50.0
}

#[inline]
const fn default_f_stop() -> f64 {
    0.0
}

#[inline]
const fn default_focus_distance_mm() -> f64 {
    0.0
}

/// Double-precision 3D CAD orbit camera with Relative-To-Eye (RTE) `f32` matrix export.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrbitCamera {
    /// Camera eye position in 3D world space (mm).
    pub eye: [f64; 3],
    /// Orbit pivot and look-at target point in 3D world space (mm).
    pub target: [f64; 3],
    /// Reference up vector used to build the orthonormal camera basis.
    pub up: [f64; 3],
    /// Vertical perspective field of view in radians.
    pub fov_y: f64,
    /// Half-height of the orthographic view volume in world units (mm).
    pub ortho_half_height: f64,
    /// Near clipping plane distance (`> 0.0`).
    pub near: f64,
    /// Far clipping plane distance (`> near`).
    pub far: f64,
    /// Active projection mode (`Perspective` or `Orthographic`).
    pub projection: ProjectionMode,
    /// Equivalent 35mm full-frame (36x24 mm sensor) focal length in millimeters.
    #[serde(default = "default_focal_length_mm")]
    pub focal_length_mm: f64,
    /// Thin-lens aperture f-number (`0.0` = pinhole / infinite depth of field).
    #[serde(default = "default_f_stop")]
    pub f_stop: f64,
    /// Focus plane distance from eye in millimeters (`<= 0.0` auto-focuses on `|target - eye|`).
    #[serde(default = "default_focus_distance_mm")]
    pub focus_distance_mm: f64,
}

impl Default for OrbitCamera {
    #[inline]
    fn default() -> Self {
        Self {
            eye: [60.0, -60.0, 48.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            fov_y: 40.0_f64.to_radians(),
            ortho_half_height: 40.0,
            near: 0.1,
            far: 10_000.0,
            projection: ProjectionMode::Perspective,
            focal_length_mm: default_focal_length_mm(),
            f_stop: default_f_stop(),
            focus_distance_mm: default_focus_distance_mm(),
        }
    }
}

impl OrbitCamera {
    /// Validates finiteness and non-degeneracy of all camera parameters.
    pub fn validate(&self) -> Result<(), ViewError> {
        for v in [self.eye, self.target, self.up] {
            if !is_finite3(v) {
                return Err(ViewError::InvalidCamera(
                    "camera vectors must be finite".to_string(),
                ));
            }
        }
        let dist = norm3(sub3(self.target, self.eye));
        if !dist.is_finite() || dist <= 1e-12 {
            return Err(ViewError::InvalidCamera(
                "camera eye and target coincide".to_string(),
            ));
        }
        let f = scale3(sub3(self.target, self.eye), 1.0 / dist);
        let side = cross3(f, self.up);
        if norm3(side) <= 1e-12 {
            return Err(ViewError::InvalidCamera(
                "camera view direction is collinear with up vector".to_string(),
            ));
        }
        if !self.fov_y.is_finite() || self.fov_y <= 0.0 || self.fov_y >= std::f64::consts::PI {
            return Err(ViewError::InvalidCamera(format!(
                "fov_y must be in (0, PI), got {}",
                self.fov_y
            )));
        }
        if !self.ortho_half_height.is_finite() || self.ortho_half_height <= 0.0 {
            return Err(ViewError::InvalidCamera(format!(
                "ortho_half_height must be finite and positive, got {}",
                self.ortho_half_height
            )));
        }
        if !self.near.is_finite()
            || !self.far.is_finite()
            || self.near <= 0.0
            || self.far <= self.near
        {
            return Err(ViewError::InvalidCamera(format!(
                "invalid clip planes near={}, far={}",
                self.near, self.far
            )));
        }
        Ok(())
    }

    /// Returns the orthonormal right-handed camera basis `(side_right, cam_up, view_forward)`.
    pub fn basis(&self) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let forward_raw = sub3(self.target, self.eye);
        let f = normalize_or(forward_raw, [0.0, 1.0, 0.0]);
        let up_seed = normalize_or(self.up, [0.0, 0.0, 1.0]);
        let mut s = cross3(f, up_seed);
        if norm3(s) <= 1e-12 {
            let alt = if f[2].abs() < 0.9 {
                [0.0, 0.0, 1.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            s = cross3(f, alt);
        }
        let s = normalize_or(s, [1.0, 0.0, 0.0]);
        let u = normalize_or(cross3(s, f), [0.0, 0.0, 1.0]);
        (s, u, f)
    }

    /// Orbits the camera around `self.target` by yaw `dx` and pitch `dy` in radians.
    ///
    /// Positive `dx` orbits rightward (model rotates counter-clockwise from above);
    /// positive `dy` tilts the camera upward.
    pub fn orbit(&mut self, dx: f64, dy: f64) {
        if !dx.is_finite() || !dy.is_finite() {
            return;
        }
        let offset = sub3(self.eye, self.target);
        let dist = norm3(offset);
        if dist <= 1e-12 {
            return;
        }
        let (s, u, _) = self.basis();
        let world_up = [0.0, 0.0, 1.0];

        // Pitch around camera right `s`, clamped away from flipping past the current pole.
        let mut offset_pitched = rotate_axis_angle(offset, s, -dy);
        let mut up_pitched = rotate_axis_angle(u, s, -dy);

        // If `up_pitched` remains aligned with Z-up and view is clear of poles, snap toward Z-up.
        let dir_pitched = normalize_or(scale3(offset_pitched, -1.0), [0.0, 1.0, 0.0]);
        let pole_cos = dot3(dir_pitched, world_up).abs();
        let yaw_axis = if pole_cos < 0.995 && dot3(up_pitched, world_up) > 0.0 {
            up_pitched = world_up;
            world_up
        } else {
            normalize_or(up_pitched, u)
        };

        offset_pitched = rotate_axis_angle(offset_pitched, yaw_axis, -dx);
        up_pitched = rotate_axis_angle(up_pitched, yaw_axis, -dx);

        let dir_final = normalize_or(offset_pitched, [0.0, -1.0, 0.0]);
        self.eye = add3(self.target, scale3(dir_final, dist));
        self.up = normalize_or(up_pitched, [0.0, 0.0, 1.0]);
    }

    /// Pans `eye` and `target` in the camera image plane.
    ///
    /// `dx` and `dy` are normalized viewport fractions (e.g., `pointer_dx / height`),
    /// where positive `dx` shifts geometry right (camera moves left) and positive `dy`
    /// shifts geometry down (camera moves up).
    pub fn pan(&mut self, dx: f64, dy: f64) {
        if !dx.is_finite() || !dy.is_finite() {
            return;
        }
        let (s, u, _) = self.basis();
        let half_h = self.target_plane_half_height();
        let span = 2.0 * half_h;
        let shift = add3(scale3(s, -dx * span), scale3(u, dy * span));
        self.eye = add3(self.eye, shift);
        self.target = add3(self.target, shift);
    }

    /// Zooms by multiplicative `factor` (`< 1.0` zooms in, `> 1.0` zooms out) while keeping
    /// the target-plane point under `(ndc_x, ndc_y)` stationary on screen.
    pub fn zoom_toward_cursor(&mut self, ndc_x: f64, ndc_y: f64, factor: f64) {
        if !ndc_x.is_finite() || !ndc_y.is_finite() || !factor.is_finite() || factor <= 0.0 {
            return;
        }
        let (s, u, f) = self.basis();
        let dist = norm3(sub3(self.target, self.eye));
        if dist <= 1e-12 {
            return;
        }

        let half_h = self.target_plane_half_height();
        let cursor_offset = add3(scale3(s, ndc_x * half_h), scale3(u, ndc_y * half_h));
        let cursor_pt = add3(self.target, cursor_offset);

        match self.projection {
            ProjectionMode::Perspective => {
                let new_dist = (dist * factor).clamp(1e-3, 1e8);
                let ratio = new_dist / dist;
                self.target = sub3(cursor_pt, scale3(cursor_offset, ratio));
                self.eye = sub3(self.target, scale3(f, new_dist));
                self.ortho_half_height = (self.ortho_half_height * ratio).clamp(1e-3, 1e8);
            }
            ProjectionMode::Orthographic => {
                let new_half_h = (self.ortho_half_height * factor).clamp(1e-3, 1e8);
                let ratio = new_half_h / self.ortho_half_height;
                self.target = sub3(cursor_pt, scale3(cursor_offset, ratio));
                self.eye = sub3(self.target, scale3(f, dist));
                self.ortho_half_height = new_half_h;
            }
        }
    }

    /// Integrates a 6-DOF [`SpaceMouseDelta`] over timestep `dt` seconds.
    pub fn apply_spacemouse(&mut self, delta: SpaceMouseDelta, dt: f64) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let (s, u, _f) = self.basis();
        let span = self.target_plane_half_height().max(1.0);
        let trans_scale = dt * span;

        let pan_shift = add3(
            scale3(s, delta.tx * trans_scale),
            scale3(u, delta.ty * trans_scale),
        );
        self.eye = add3(self.eye, pan_shift);
        self.target = add3(self.target, pan_shift);

        if delta.tz.is_finite() && delta.tz != 0.0 {
            let factor = (-delta.tz * dt).exp().clamp(0.1, 10.0);
            self.zoom_toward_cursor(0.0, 0.0, factor);
        }

        if delta.rx.is_finite() && delta.ry.is_finite() && (delta.rx != 0.0 || delta.ry != 0.0) {
            self.orbit(delta.ry * dt, delta.rx * dt);
        }

        if delta.rz.is_finite() && delta.rz != 0.0 {
            let (_, u_cur, f_cur) = self.basis();
            self.up = normalize_or(rotate_axis_angle(u_cur, f_cur, delta.rz * dt), u_cur);
        }
    }

    /// Snaps the camera orientation along `dir_to_eye` (pointing from target toward eye),
    /// using an optional `up_hint` (falling back to Z-up or Y-up near poles) and optionally
    /// framing `bbox`.
    pub fn snap_direction(
        &mut self,
        dir_to_eye: [f64; 3],
        up_hint: Option<[f64; 3]>,
        bbox: Option<([f64; 3], [f64; 3])>,
    ) {
        if !is_finite3(dir_to_eye) || norm3(dir_to_eye) <= 1e-12 {
            return;
        }
        let dir = normalize_or(dir_to_eye, [0.0, -1.0, 0.0]);
        let up = up_hint
            .filter(|&u| is_finite3(u) && norm3(u) > 1e-12)
            .map(|u| normalize_or(u, [0.0, 0.0, 1.0]))
            .filter(|&u| norm3(cross3(dir, u)) > 1e-6)
            .unwrap_or_else(|| {
                let z_up = [0.0, 0.0, 1.0];
                if norm3(cross3(dir, z_up)) > 1e-6 {
                    z_up
                } else if dir[2] >= 0.0 {
                    [0.0, 1.0, 0.0]
                } else {
                    [0.0, -1.0, 0.0]
                }
            });

        let dist = match bbox {
            Some((min, max)) if is_finite3(min) && is_finite3(max) => {
                let center = scale3(add3(min, max), 0.5);
                let radius = (0.5 * norm3(sub3(max, min))).max(1e-3);
                self.target = center;
                let half_fov = (0.5 * self.fov_y).max(1e-3);
                let d = (radius / half_fov.sin()) * 1.25;
                self.ortho_half_height = radius * 1.15;
                self.near = (d - radius * 3.0).max(radius * 1e-3);
                self.far = (d * 20.0)
                    .max(radius * 40.0)
                    .max(5_000.0)
                    .max(self.near + 100.0);
                d
            }
            _ => norm3(sub3(self.eye, self.target)).max(1.0),
        };

        self.eye = add3(self.target, scale3(dir, dist));
        self.up = up;
    }

    /// Snaps the camera orientation to a [`StandardView`], optionally framing `bbox`.
    pub fn snap_view(&mut self, view: StandardView, bbox: Option<([f64; 3], [f64; 3])>) {
        let (dir_to_eye, up) = match view {
            StandardView::Front => ([0.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
            StandardView::Back => ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            StandardView::Left => ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            StandardView::Right => ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            StandardView::Top => ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            StandardView::Bottom => ([0.0, 0.0, -1.0], [0.0, -1.0, 0.0]),
            StandardView::Isometric => ([1.0, -1.0, 1.0], [0.0, 0.0, 1.0]),
            StandardView::Trimetric => ([1.2, -1.7, 0.9], [0.0, 0.0, 1.0]),
        };
        self.snap_direction(dir_to_eye, Some(up), bbox);
    }

    /// Frames the axis-aligned bounding box `[min, max]` for viewport aspect ratio `aspect`.
    pub fn fit_bounds(&mut self, min: [f64; 3], max: [f64; 3], aspect: f64) {
        if !is_finite3(min) || !is_finite3(max) {
            return;
        }
        let aspect = sanitize_aspect(aspect);
        let center = scale3(add3(min, max), 0.5);
        let extent = sub3(max, min);
        let radius = (0.5 * norm3(extent)).max(1e-3);
        let (_, _, f) = self.basis();

        let half_fov_y = (0.5 * self.fov_y).max(1e-3);
        let tan_y = half_fov_y.tan();
        let half_fov_x = (aspect * tan_y).atan();
        let sin_min = half_fov_y.sin().min(half_fov_x.sin()).max(1e-3);
        let dist = (radius / sin_min) * 1.35;

        self.target = center;
        self.eye = sub3(center, scale3(f, dist));
        self.ortho_half_height = radius * 1.30 / aspect.min(1.0);
        self.near = (dist - radius * 3.0).max(radius * 1e-3);
        self.far = (dist * 20.0)
            .max(radius * 40.0)
            .max(5_000.0)
            .max(self.near + 100.0);
    }

    /// Computes the column-major 64-bit view matrix mapping world space to camera space.
    pub fn view_matrix_f64(&self) -> [[f64; 4]; 4] {
        self.view_matrix_shifted_f64([0.0, 0.0, 0.0])
    }

    /// Computes the column-major 64-bit WebGPU `[0, 1]` depth projection matrix.
    pub fn proj_matrix_f64(&self, aspect: f64) -> [[f64; 4]; 4] {
        let aspect = sanitize_aspect(aspect);
        let near = self.near.max(1e-6);
        let far = self.far.max(near + 1e-3);

        match self.projection {
            ProjectionMode::Perspective => {
                let f = 1.0 / (0.5 * self.fov_y).tan().max(1e-6);
                let inv_nf = 1.0 / (far - near);
                [
                    [f / aspect, 0.0, 0.0, 0.0],
                    [0.0, f, 0.0, 0.0],
                    [0.0, 0.0, -far * inv_nf, -1.0],
                    [0.0, 0.0, -(far * near) * inv_nf, 0.0],
                ]
            }
            ProjectionMode::Orthographic => {
                let hh = self.ortho_half_height.max(1e-6);
                let hw = hh * aspect;
                let inv_nf = 1.0 / (far - near);
                [
                    [1.0 / hw, 0.0, 0.0, 0.0],
                    [0.0, 1.0 / hh, 0.0, 0.0],
                    [0.0, 0.0, -inv_nf, 0.0],
                    [0.0, 0.0, -near * inv_nf, 1.0],
                ]
            }
        }
    }

    /// Computes the Relative-To-Eye (RTE) `f32` column-major view-projection matrix
    /// with `origin_shift` subtracted from camera `eye` in `f64` before `f32` conversion.
    pub fn view_proj_rte_f32(&self, origin_shift: [f64; 3], aspect: f64) -> [[f32; 4]; 4] {
        let view = self.view_matrix_shifted_f64(origin_shift);
        let proj = self.proj_matrix_f64(aspect);
        let vp = mul_mat4_f64(&proj, &view);
        [
            [
                vp[0][0] as f32,
                vp[0][1] as f32,
                vp[0][2] as f32,
                vp[0][3] as f32,
            ],
            [
                vp[1][0] as f32,
                vp[1][1] as f32,
                vp[1][2] as f32,
                vp[1][3] as f32,
            ],
            [
                vp[2][0] as f32,
                vp[2][1] as f32,
                vp[2][2] as f32,
                vp[2][3] as f32,
            ],
            [
                vp[3][0] as f32,
                vp[3][1] as f32,
                vp[3][2] as f32,
                vp[3][3] as f32,
            ],
        ]
    }

    /// Sets the 35mm full-frame equivalent focal length in millimeters, clamping to `[12.0, 200.0]`,
    /// and updates `fov_y` for a 24 mm vertical sensor height.
    #[inline]
    pub fn set_focal_length_mm(&mut self, focal_mm: f64) {
        let clamped = if focal_mm.is_finite() {
            focal_mm.clamp(12.0, 200.0)
        } else {
            default_focal_length_mm()
        };
        self.focal_length_mm = clamped;
        self.fov_y = 2.0 * (12.0 / clamped).atan();
    }

    /// Computes a world-space thin-lens depth-of-field ray `(origin, unit_dir)` at normalized
    /// device coordinates `(ndc_x, ndc_y)` using Shirley-Chiu concentric disk mapping on
    /// `(lens_u, lens_v)` in `[0.0, 1.0]^2`.
    ///
    /// Falls back to [`OrbitCamera::screen_ray`] when `f_stop <= 0.0` or in orthographic mode.
    pub fn thin_lens_ray(
        &self,
        ndc_x: f64,
        ndc_y: f64,
        aspect: f64,
        lens_u: f64,
        lens_v: f64,
    ) -> ([f64; 3], [f64; 3]) {
        let (pinhole_origin, pinhole_dir) = self.screen_ray(ndc_x, ndc_y, aspect);
        if self.projection != ProjectionMode::Perspective
            || !self.f_stop.is_finite()
            || self.f_stop <= 0.0
        {
            return (pinhole_origin, pinhole_dir);
        }

        let focal_mm = if self.focal_length_mm.is_finite() && self.focal_length_mm > 0.0 {
            self.focal_length_mm
        } else {
            default_focal_length_mm()
        };
        let aperture_radius = (focal_mm / self.f_stop) * 0.5;
        if !aperture_radius.is_finite() {
            return (pinhole_origin, pinhole_dir);
        }
        let focus_dist = if self.focus_distance_mm.is_finite() && self.focus_distance_mm > 0.0 {
            self.focus_distance_mm
        } else {
            norm3(sub3(self.target, self.eye)).max(1e-3)
        };

        let (s, u, f) = self.basis();
        let cos_view = dot3(pinhole_dir, f).max(1e-6);
        let p_focus = add3(pinhole_origin, scale3(pinhole_dir, focus_dist / cos_view));

        let (dx, dy) = concentric_sample_disk(lens_u, lens_v);
        let lens_origin = add3(
            pinhole_origin,
            add3(
                scale3(s, dx * aperture_radius),
                scale3(u, dy * aperture_radius),
            ),
        );
        let dir = normalize_or(sub3(p_focus, lens_origin), pinhole_dir);
        (lens_origin, dir)
    }

    /// Computes the world-space picking ray `(origin, unit_dir)` at normalized device
    /// coordinates `(ndc_x, ndc_y)` in `[-1.0, 1.0]^2` for viewport aspect `aspect`.
    pub fn screen_ray(&self, ndc_x: f64, ndc_y: f64, aspect: f64) -> ([f64; 3], [f64; 3]) {
        let aspect = sanitize_aspect(aspect);
        let (s, u, f) = self.basis();
        match self.projection {
            ProjectionMode::Perspective => {
                let tan_half = (0.5 * self.fov_y).tan().max(1e-6);
                let dir_raw = add3(
                    f,
                    add3(
                        scale3(s, ndc_x * aspect * tan_half),
                        scale3(u, ndc_y * tan_half),
                    ),
                );
                (self.eye, normalize_or(dir_raw, f))
            }
            ProjectionMode::Orthographic => {
                let hh = self.ortho_half_height.max(1e-6);
                let hw = hh * aspect;
                let origin = add3(self.eye, add3(scale3(s, ndc_x * hw), scale3(u, ndc_y * hh)));
                (origin, f)
            }
        }
    }

    /// Projects a 3D world point `p` into viewport pixel coordinates `[x_px, y_px, depth_ndc]`.
    ///
    /// Returns `None` if `p` lies behind the near plane or outside `[0.0, 1.0]` clip depth.
    pub fn project_point(&self, p: [f64; 3], width: u32, height: u32) -> Option<[f32; 3]> {
        if width == 0 || height == 0 || !is_finite3(p) {
            return None;
        }
        let aspect = (width as f64) / (height as f64);
        let view = self.view_matrix_f64();
        let proj = self.proj_matrix_f64(aspect);
        let vp = mul_mat4_f64(&proj, &view);
        let clip = mul_mat4_vec4(&vp, [p[0], p[1], p[2], 1.0]);
        if !clip[3].is_finite() || clip[3] <= 1e-12 {
            return None;
        }
        let ndc_x = clip[0] / clip[3];
        let ndc_y = clip[1] / clip[3];
        let ndc_z = clip[2] / clip[3];
        if !ndc_x.is_finite()
            || !ndc_y.is_finite()
            || !ndc_z.is_finite()
            || !(0.0..=1.0).contains(&ndc_z)
        {
            return None;
        }
        let px = ((ndc_x + 1.0) * 0.5 * (width as f64)) as f32;
        let py = ((1.0 - ndc_y) * 0.5 * (height as f64)) as f32;
        Some([px, py, ndc_z as f32])
    }

    /// Projects a world point to full-precision `[ndc_x, ndc_y, ndc_z]` (`None` if behind camera).
    pub(crate) fn project_ndc_f64(&self, p: [f64; 3], aspect: f64) -> Option<[f64; 3]> {
        if !is_finite3(p) {
            return None;
        }
        let view = self.view_matrix_f64();
        let proj = self.proj_matrix_f64(aspect);
        let vp = mul_mat4_f64(&proj, &view);
        let clip = mul_mat4_vec4(&vp, [p[0], p[1], p[2], 1.0]);
        if !clip[3].is_finite() || clip[3] <= 1e-12 {
            return None;
        }
        let inv_w = 1.0 / clip[3];
        Some([clip[0] * inv_w, clip[1] * inv_w, clip[2] * inv_w])
    }

    /// Projects a world point to clip-space `[x, y, z, w]` using RTE shifted coordinates.
    pub(crate) fn project_clip_f64(&self, p: [f64; 3], aspect: f64) -> [f64; 4] {
        let view = self.view_matrix_f64();
        let proj = self.proj_matrix_f64(aspect);
        let vp = mul_mat4_f64(&proj, &view);
        mul_mat4_vec4(&vp, [p[0], p[1], p[2], 1.0])
    }

    fn view_matrix_shifted_f64(&self, origin_shift: [f64; 3]) -> [[f64; 4]; 4] {
        let (s, u, f) = self.basis();
        let eye_rel = sub3(self.eye, origin_shift);
        [
            [s[0], u[0], -f[0], 0.0],
            [s[1], u[1], -f[1], 0.0],
            [s[2], u[2], -f[2], 0.0],
            [-dot3(s, eye_rel), -dot3(u, eye_rel), dot3(f, eye_rel), 1.0],
        ]
    }

    #[inline]
    fn target_plane_half_height(&self) -> f64 {
        match self.projection {
            ProjectionMode::Perspective => {
                let dist = norm3(sub3(self.target, self.eye)).max(1e-3);
                dist * (0.5 * self.fov_y).tan().max(1e-6)
            }
            ProjectionMode::Orthographic => self.ortho_half_height.max(1e-6),
        }
    }
}

#[inline]
fn concentric_sample_disk(u: f64, v: f64) -> (f64, f64) {
    let u_off =
        2.0 * (if u.is_finite() {
            u.clamp(0.0, 1.0)
        } else {
            0.5
        }) - 1.0;
    let v_off =
        2.0 * (if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.5
        }) - 1.0;
    if u_off == 0.0 && v_off == 0.0 {
        return (0.0, 0.0);
    }
    let (r, theta) = if u_off.abs() > v_off.abs() {
        (u_off, std::f64::consts::FRAC_PI_4 * (v_off / u_off))
    } else {
        (
            v_off,
            std::f64::consts::FRAC_PI_2 - std::f64::consts::FRAC_PI_4 * (u_off / v_off),
        )
    };
    (r * theta.cos(), r * theta.sin())
}

#[inline]
fn sanitize_aspect(aspect: f64) -> f64 {
    if aspect.is_finite() && aspect > 1e-6 {
        aspect
    } else {
        1.0
    }
}

#[inline]
pub(crate) fn is_finite3(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
pub(crate) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
pub(crate) fn normalize_or(a: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let len = norm3(a);
    if len.is_finite() && len > 1e-12 {
        [a[0] / len, a[1] / len, a[2] / len]
    } else {
        fallback
    }
}

#[inline]
pub(crate) fn orthonormal_basis(n: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let seed = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = normalize_or(cross3(seed, n), [1.0, 0.0, 0.0]);
    let v = normalize_or(cross3(n, u), [0.0, 1.0, 0.0]);
    (u, v)
}

fn rotate_axis_angle(v: [f64; 3], axis: [f64; 3], angle: f64) -> [f64; 3] {
    let k = normalize_or(axis, [0.0, 0.0, 1.0]);
    let (s, c) = angle.sin_cos();
    let k_cross_v = cross3(k, v);
    let k_dot_v = dot3(k, v);
    add3(
        add3(scale3(v, c), scale3(k_cross_v, s)),
        scale3(k, k_dot_v * (1.0 - c)),
    )
}

/// Multiplies two column-major 4x4 matrices `a * b`.
pub(crate) fn mul_mat4_f64(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut out = [[0.0_f64; 4]; 4];
    for (col_idx, out_col) in out.iter_mut().enumerate() {
        for (row_idx, cell) in out_col.iter_mut().enumerate() {
            *cell = a[0][row_idx] * b[col_idx][0]
                + a[1][row_idx] * b[col_idx][1]
                + a[2][row_idx] * b[col_idx][2]
                + a[3][row_idx] * b[col_idx][3];
        }
    }
    out
}

/// Multiplies a column-major 4x4 matrix by a 4-vector `m * v`.
#[inline]
pub(crate) fn mul_mat4_vec4(m: &[[f64; 4]; 4], v: [f64; 4]) -> [f64; 4] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2] + m[3][0] * v[3],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2] + m[3][1] * v[3],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2] + m[3][2] * v[3],
        m[0][3] * v[0] + m[1][3] * v[1] + m[2][3] * v[2] + m[3][3] * v[3],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[inline]
    fn mul_mat4_f32_vec4(m: &[[f32; 4]; 4], v: [f32; 4]) -> [f32; 4] {
        [
            m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2] + m[3][0] * v[3],
            m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2] + m[3][1] * v[3],
            m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2] + m[3][2] * v[3],
            m[0][3] * v[0] + m[1][3] * v[1] + m[2][3] * v[2] + m[3][3] * v[3],
        ]
    }

    #[test]
    fn orbit_pan_zoom_spacemouse_viewcube_and_rte_precision() -> Result<(), ViewError> {
        let mut cam = OrbitCamera::default();
        cam.validate()?;

        // ViewCube Front snap: looking along +Y, X right, Z up.
        cam.snap_view(
            StandardView::Front,
            Some(([0.0, 0.0, 0.0], [20.0, 10.0, 10.0])),
        );
        cam.validate()?;
        let (s, u, f) = cam.basis();
        assert!((s[0] - 1.0).abs() < 1e-12);
        assert!((u[2] - 1.0).abs() < 1e-12);
        assert!((f[1] - 1.0).abs() < 1e-12);

        // Orbit around Z and pitch.
        let eye_before = cam.eye;
        cam.orbit(0.4, 0.2);
        cam.validate()?;
        assert!(norm3(sub3(cam.eye, eye_before)) > 1.0);
        let dist_after_orbit = norm3(sub3(cam.eye, cam.target));
        assert!((dist_after_orbit - norm3(sub3(eye_before, cam.target))).abs() < 1e-9);

        // Pan keeps eye-to-target vector invariant.
        let dir_before = sub3(cam.target, cam.eye);
        cam.pan(0.25, -0.1);
        let dir_after = sub3(cam.target, cam.eye);
        assert!(norm3(sub3(dir_after, dir_before)) < 1e-9);

        // Zoom toward off-center cursor keeps the cursor point fixed in NDC (aspect = 1.0).
        cam.snap_view(
            StandardView::Front,
            Some(([0.0, 0.0, 0.0], [20.0, 10.0, 10.0])),
        );
        let (ray_o, ray_d) = cam.screen_ray(0.5, -0.25, 1.0);
        let t_plane = dot3(sub3(cam.target, ray_o), cam.basis().2) / dot3(ray_d, cam.basis().2);
        let p_under_cursor = add3(ray_o, scale3(ray_d, t_plane));
        let proj_before = cam
            .project_point(p_under_cursor, 400, 400)
            .ok_or_else(|| ViewError::InvalidCamera("failed projection before zoom".to_string()))?;
        cam.zoom_toward_cursor(0.5, -0.25, 0.6);
        let proj_after = cam
            .project_point(p_under_cursor, 400, 400)
            .ok_or_else(|| ViewError::InvalidCamera("failed projection after zoom".to_string()))?;
        assert!((proj_before[0] - proj_after[0]).abs() < 1e-3);
        assert!((proj_before[1] - proj_after[1]).abs() < 1e-3);

        // 6-DOF motion controller integration moves camera smoothly.
        let eye_sm = cam.eye;
        cam.apply_spacemouse(
            SpaceMouseDelta {
                tx: 0.5,
                ty: -0.2,
                tz: 0.3,
                rx: 0.1,
                ry: -0.2,
                rz: 0.0,
            },
            0.016,
        );
        cam.validate()?;
        assert!(norm3(sub3(cam.eye, eye_sm)) > 1e-4);

        // Large-coordinate RTE precision check at 10^6 mm offset.
        let origin_shift = [1_000_000.0, -2_000_000.0, 500_000.0];
        let mut far_cam = OrbitCamera::default();
        far_cam.fit_bounds(
            add3(origin_shift, [0.0, 0.0, 0.0]),
            add3(origin_shift, [20.0, 20.0, 20.0]),
            16.0 / 9.0,
        );
        let p_world = add3(origin_shift, [7.25, 11.5, 4.75]);
        let p_rte = [
            (p_world[0] - origin_shift[0]) as f32,
            (p_world[1] - origin_shift[1]) as f32,
            (p_world[2] - origin_shift[2]) as f32,
        ];
        let vp_rte = far_cam.view_proj_rte_f32(origin_shift, 16.0 / 9.0);
        let clip_rte = mul_mat4_f32_vec4(&vp_rte, [p_rte[0], p_rte[1], p_rte[2], 1.0]);
        let ndc_rte = [
            clip_rte[0] / clip_rte[3],
            clip_rte[1] / clip_rte[3],
            clip_rte[2] / clip_rte[3],
        ];
        let ndc_exact = far_cam
            .project_ndc_f64(p_world, 16.0 / 9.0)
            .ok_or_else(|| ViewError::InvalidCamera("RTE test point behind camera".to_string()))?;
        assert!((f64::from(ndc_rte[0]) - ndc_exact[0]).abs() < 1e-4);
        assert!((f64::from(ndc_rte[1]) - ndc_exact[1]).abs() < 1e-4);
        assert!((f64::from(ndc_rte[2]) - ndc_exact[2]).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn camera_far_exceeds_grid_fade_radius_after_fit_and_snap() -> Result<(), ViewError> {
        for (bmin, bmax) in [
            ([0.0, 0.0, 0.0], [80.0, 40.0, 60.0]),
            ([-1000.0, -500.0, 0.0], [1000.0, 500.0, 400.0]),
        ] {
            let mut cam = OrbitCamera::default();
            cam.fit_bounds(bmin, bmax, 16.0 / 9.0);
            cam.validate()?;
            let dist = norm3(sub3(cam.eye, cam.target));
            let fade_radius = (dist * 4.5).clamp(40.0, 50_000.0);
            assert!(
                cam.far > fade_radius,
                "fit_bounds far ({}) must exceed fade_radius ({fade_radius})",
                cam.far
            );

            cam.snap_view(StandardView::Isometric, Some((bmin, bmax)));
            cam.validate()?;
            let snap_dist = norm3(sub3(cam.eye, cam.target));
            let snap_fade = (snap_dist * 4.5).clamp(40.0, 50_000.0);
            assert!(
                cam.far > snap_fade,
                "snap_view far ({}) must exceed fade_radius ({snap_fade})",
                cam.far
            );
        }
        Ok(())
    }

    #[test]
    fn nav_presets_have_non_conflicting_button_modifier_mappings() {
        for &preset in NavPreset::all() {
            assert!(!preset.label().is_empty());
            let b = preset.bindings();
            assert_ne!(b.orbit, b.pan, "orbit and pan chords must be distinct");
            assert_eq!(
                preset.resolve_drag(b.orbit.button, b.orbit.modifiers),
                Some(NavAction::Orbit)
            );
            assert_eq!(
                preset.resolve_drag(b.pan.button, b.pan.modifiers),
                Some(NavAction::Pan)
            );
            if let Some(pan_alt) = b.pan_alt {
                assert_ne!(pan_alt, b.orbit);
                assert_ne!(pan_alt, b.pan);
                assert_eq!(
                    preset.resolve_drag(pan_alt.button, pan_alt.modifiers),
                    Some(NavAction::Pan)
                );
            }
            if let Some(zoom) = b.zoom_drag {
                assert_ne!(zoom, b.orbit);
                assert_ne!(zoom, b.pan);
                if let Some(pan_alt) = b.pan_alt {
                    assert_ne!(zoom, pan_alt);
                }
                assert_eq!(
                    preset.resolve_drag(zoom.button, zoom.modifiers),
                    Some(NavAction::Zoom)
                );
            }
            // Unmodified left drag must never hijack selection.
            assert_eq!(
                preset.resolve_drag(NavMouseButton::Left, NavModifiers::none()),
                None
            );
        }

        // Spot-check specific CAD chord conventions.
        assert_eq!(
            NavPreset::ShiftMiddleOrbit.resolve_drag(NavMouseButton::Middle, NavModifiers::shift()),
            Some(NavAction::Orbit)
        );
        assert_eq!(
            NavPreset::ShiftMiddleOrbit.resolve_drag(NavMouseButton::Middle, NavModifiers::none()),
            Some(NavAction::Pan)
        );
        assert_eq!(
            NavPreset::AltLeftOrbit.resolve_drag(NavMouseButton::Left, NavModifiers::alt()),
            Some(NavAction::Orbit)
        );
        assert_eq!(
            NavPreset::AltLeftOrbit.resolve_drag(NavMouseButton::Right, NavModifiers::alt()),
            Some(NavAction::Zoom)
        );
        assert_eq!(
            NavPreset::MiddleRightChordOrbit
                .resolve_drag(NavMouseButton::MiddleRightChord, NavModifiers::none()),
            Some(NavAction::Orbit)
        );
        assert!(NavPreset::Trackpad.bindings().two_finger_pan);
        assert!(!NavPreset::Calibr.bindings().two_finger_pan);
        assert_eq!(
            NavPreset::Calibr.resolve_drag(NavMouseButton::Right, NavModifiers::none()),
            Some(NavAction::Orbit)
        );
        assert_eq!(
            NavPreset::Calibr.resolve_drag(NavMouseButton::Middle, NavModifiers::none()),
            Some(NavAction::Pan)
        );
        assert_eq!(
            NavPreset::Calibr.resolve_drag(NavMouseButton::Middle, NavModifiers::shift()),
            Some(NavAction::Pan)
        );
        assert_eq!(
            NavPreset::RightDrag.resolve_drag(NavMouseButton::Right, NavModifiers::none()),
            Some(NavAction::Orbit)
        );
        assert_eq!(
            NavPreset::RightDrag.resolve_drag(NavMouseButton::Middle, NavModifiers::none()),
            Some(NavAction::Pan)
        );
    }

    #[test]
    fn fit_bounds_frames_full_part_with_comfortable_margin() -> Result<(), ViewError> {
        let min = [0.0, 0.0, 0.0];
        let max = [76.0, 90.0, 92.0];
        let aspect = 16.0 / 9.0;

        let mut cam = OrbitCamera::default();
        cam.snap_view(StandardView::Isometric, None);
        cam.fit_bounds(min, max, aspect);

        let extent = sub3(max, min);
        let radius = 0.5 * norm3(extent);
        let half_fov_y = 0.5 * cam.fov_y;
        let half_fov_x = (aspect * half_fov_y.tan()).atan();
        let sin_min = half_fov_y.sin().min(half_fov_x.sin());
        let expected_dist = (radius / sin_min) * 1.35;
        let actual_dist = norm3(sub3(cam.eye, cam.target));
        assert!((actual_dist - expected_dist).abs() < 1e-6);

        let expected_ortho_hh = radius * 1.30 / aspect.min(1.0);
        assert!((cam.ortho_half_height - expected_ortho_hh).abs() < 1e-6);

        // Every corner of the bounding box must project comfortably inside NDC with breathing room.
        for &x in &[min[0], max[0]] {
            for &y in &[min[1], max[1]] {
                for &z in &[min[2], max[2]] {
                    let ndc = cam.project_ndc_f64([x, y, z], aspect).ok_or_else(|| {
                        ViewError::InvalidCamera("corner behind camera".to_owned())
                    })?;
                    assert!(
                        ndc[0].abs() < 0.85 && ndc[1].abs() < 0.85,
                        "corner [{x}, {y}, {z}] too close to viewport edge: ndc={ndc:?}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn focal_length_and_thin_lens_ray_converge_on_focus_plane() -> Result<(), ViewError> {
        let mut cam = OrbitCamera::default();
        assert!((cam.focal_length_mm - 50.0).abs() < 1e-12);
        assert_eq!(cam.f_stop, 0.0);
        assert_eq!(cam.focus_distance_mm, 0.0);

        cam.set_focal_length_mm(85.0);
        assert!((cam.focal_length_mm - 85.0).abs() < 1e-12);
        assert!((cam.fov_y - 2.0 * (12.0 / 85.0_f64).atan()).abs() < 1e-12);

        cam.set_focal_length_mm(5.0);
        assert!((cam.focal_length_mm - 12.0).abs() < 1e-12);
        cam.set_focal_length_mm(500.0);
        assert!((cam.focal_length_mm - 200.0).abs() < 1e-12);

        // Pinhole fallback when f_stop == 0.0.
        cam.set_focal_length_mm(50.0);
        cam.f_stop = 0.0;
        let pin = cam.screen_ray(0.25, -0.1, 1.5);
        let thin_pin = cam.thin_lens_ray(0.25, -0.1, 1.5, 0.9, 0.1);
        assert!(norm3(sub3(pin.0, thin_pin.0)) < 1e-12);
        assert!(norm3(sub3(pin.1, thin_pin.1)) < 1e-12);

        // With finite f-stop, all lens samples converge on the focus plane.
        cam.eye = [0.0, -100.0, 0.0];
        cam.target = [0.0, 0.0, 0.0];
        cam.up = [0.0, 0.0, 1.0];
        cam.f_stop = 2.0;
        cam.focus_distance_mm = 0.0; // auto-focuses at 100 mm
        cam.validate()?;

        let (p_orig, p_dir) = cam.screen_ray(0.2, 0.15, 1.0);
        let (_, _, fwd) = cam.basis();
        let expected_focus = add3(p_orig, scale3(p_dir, 100.0 / dot3(p_dir, fwd)));

        for &(u, v) in &[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.25, 0.75)] {
            let (l_orig, l_dir) = cam.thin_lens_ray(0.2, 0.15, 1.0, u, v);
            let offset = norm3(sub3(l_orig, cam.eye));
            // Aperture radius = (50 / 2) * 0.5 = 12.5 mm.
            assert!(offset > 0.0 && offset <= 12.5 + 1e-9);
            let t = dot3(sub3(expected_focus, l_orig), fwd) / dot3(l_dir, fwd);
            let hit_focus = add3(l_orig, scale3(l_dir, t));
            assert!(
                norm3(sub3(hit_focus, expected_focus)) < 1e-9,
                "lens ray did not converge to focus point"
            );
        }
        Ok(())
    }

    #[test]
    fn snap_direction_orients_arbitrary_directions_and_handles_poles_and_bbox()
    -> Result<(), ViewError> {
        let mut cam = OrbitCamera::default();
        let bbox = Some(([-10.0, -20.0, -5.0], [30.0, 20.0, 15.0]));

        // Edge direction [0, -1, 1] with default Z-up.
        cam.snap_direction([0.0, -1.0, 1.0], None, bbox);
        cam.validate()?;
        assert!(norm3(sub3(cam.target, [10.0, 0.0, 5.0])) < 1e-9);
        let dir = normalize_or(sub3(cam.eye, cam.target), [0.0; 3]);
        let exp = normalize_or([0.0, -1.0, 1.0], [0.0; 3]);
        assert!(norm3(sub3(dir, exp)) < 1e-12);
        assert!(norm3(sub3(cam.up, [0.0, 0.0, 1.0])) < 1e-12);

        // Polar direction +Z with collinear Z-up hint falls back to +Y up.
        cam.snap_direction([0.0, 0.0, 1.0], Some([0.0, 0.0, 1.0]), None);
        cam.validate()?;
        assert!(norm3(sub3(cam.up, [0.0, 1.0, 0.0])) < 1e-12);

        // Zero / non-finite direction leaves camera unchanged.
        let saved = cam;
        cam.snap_direction([0.0, 0.0, 0.0], None, None);
        assert_eq!(cam, saved);
        cam.snap_direction([f64::NAN, 0.0, 1.0], None, None);
        assert_eq!(cam, saved);
        Ok(())
    }
}
